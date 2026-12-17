# SPDX-License-Identifier: Apache-2.0

import itertools
import threading
import time
import webbrowser
from typing import NoReturn

import click
from requests.exceptions import ConnectionError

from gbcli.client import GBClient
from gbcli.commands.common_options import context_option
from gbcli.services import service_context
from gbcli.utils.click_utils import FileOrStringParamType
from gbcli.utils.context import ContextError, cli_config, github_domain
from gbcli.utils.gbconstants import PROJECT_NAME, SSO_REDIRECT_PORT
from gbcli.utils.gbcredentials import SSO_PROVIDER, ConfigLockException, GBCredentials
from gbcli.utils.gbserver_errors import GBServerHTTPError
from gbcli.utils.utils import check_runnable_browser, local_browser_unavailable_reason
from gbcommon.types.constants import get_gh_credentials_section

# Maps user-facing provider names to internal credential keys.
# Multiple synonyms may map to the same internal value.
_PROVIDER_TO_INTERNAL = {
    "github": "github",
    "sso": SSO_PROVIDER,
    "gbserver": "apikey",
    "apikey": "apikey",
}
# Canonical display name for each internal value.
_INTERNAL_TO_DISPLAY = {"github": "github", SSO_PROVIDER: "sso", "apikey": "apikey"}


def str_exc_chain(exc) -> str:
    result = str(exc)
    if exc.__cause__:
        result += " caused by: " + str_exc_chain(exc.__cause__)
        # print('\nThe above exception was the direct cause...')
    elif exc.__context__:
        result += " context: " + str_exc_chain(exc.__context__)
        # print('\nDuring handling of the above exception, ...')
    return result


def execute_with_spinner(fn, *args, **kwargs):
    """
    Runs a function with a spinner while waiting for it to complete.
    - `fn`: The function to execute.
    - `*args`: Positional arguments for `fn`.
    - `**kwargs`: Keyword arguments for `fn`.
    """
    stop_event = threading.Event()

    # Start spinner in a separate thread
    spinner_thread = threading.Thread(target=spinner_running, args=(stop_event,))
    spinner_thread.start()

    try:
        result = fn(*args, **kwargs)  # Call the provided function

    finally:
        stop_event.set()  # Stop spinner thread
        spinner_thread.join()  # Ensure spinner stops
    return result


def spinner_running(stop_event):
    """Displays a spinner until `stop_event` is set."""
    spinner = itertools.cycle(["-", "\\", "|", "/"])  # Spinner characters
    while not stop_event.is_set():
        click.echo(f"\rProcessing... {next(spinner)}", nl=False)
        time.sleep(0.1)


@click.group("auth")
@click.pass_context
def cli(ctx):
    """Authenticate a user"""
    # ctx.log(f"Authenticate a user")
    pass


@cli.command()
@click.option(
    "--token",
    is_flag=False,
    flag_value="flag",
    help="Provide a GitHub token value. If ommitted, a new one will be generated for you.",
    type=FileOrStringParamType(),
)
@click.option(
    "--api-key",
    "use_api_key",
    is_flag=True,
    default=False,
    help="Login with gbserver API credentials (GBSERVER_API_USER / GBSERVER_API_KEY).",
)
@click.option(
    "--sso",
    is_flag=True,
    default=False,
    help="Login via the gbserver's SSO (OIDC) provider.",
)
@click.option(
    "--remote",
    is_flag=True,
    default=False,
    help="With --sso, when the CLI can't receive the browser redirect (e.g. over SSH): "
    "sign in on any device and paste the verification code.",
)
@click.option(
    "--redirect-port",
    type=click.IntRange(1, 65535),
    default=None,
    help=f"With --sso: local port for the browser redirect (default: {SSO_REDIRECT_PORT}); "
    "must match the SSO provider's registration.",
)
@click.option(
    "--server",
    default=None,
    help="The gbserver to log in to (https://...). Saves it as a context and "
    "switches to it.",
)
@click.option(
    "--context",
    "context_name",
    default=None,
    help="With --server: the context name (default: the server's deployment name). "
    "Without: the existing context to log in to again.",
)
@click.pass_context
def login(
    ctx,
    token,
    use_api_key,
    sso,
    remote,
    redirect_port,
    server,
    context_name,
):
    """Login, optionally to a new server (--server)."""
    # Validate mutually exclusive options
    selected = sum([bool(token), use_api_key, sso])
    if selected > 1:
        click.echo(
            "Error: --token, --api-key, and --sso are mutually exclusive.",
            err=True,
        )
        ctx.exit(1)
        return
    if (remote or redirect_port is not None) and not sso:
        click.echo("Error: --remote and --redirect-port require --sso.", err=True)
        ctx.exit(1)
        return
    if remote and redirect_port is not None:
        click.echo("Error: --redirect-port does not apply with --remote.", err=True)
        ctx.exit(1)
        return

    requested = (
        "sso" if sso else "apikey" if use_api_key else "github" if token else None
    )
    try:
        target = service_context.prepare_login(server, context_name)
        chosen = service_context.choose_provider(target, requested)
    except ContextError as e:
        click.echo(f"❌ Error: {e}", err=True)
        ctx.exit(1)
        return
    sso, use_api_key = chosen == "sso", chosen == "apikey"

    with service_context.logging_in(target):
        ok = _login_flow(ctx, token, use_api_key, sso, remote, redirect_port)
    if ok:
        for message in service_context.finish_login(target, switch=bool(server)):
            click.echo(message)


def _login_flow(ctx, token, use_api_key, sso, remote, redirect_port) -> bool:
    """Run one provider's login against the active context; True on success."""
    auth_client = GBClient.Auth()

    # ---- SSO flow ----
    if sso:
        click.echo(f"🔒 {PROJECT_NAME} SSO login")
        if not remote:
            reason = local_browser_unavailable_reason()
            if reason:
                click.echo(
                    f"Error: can't receive the login redirect here ({reason}). "
                    "Use 'gb auth login --sso --remote', or set BROWSER if the "
                    "redirect can reach this machine (e.g. SSH port forwarding).",
                    err=True,
                )
                ctx.exit(1)
                return False
        try:
            if remote:

                def _show_url(url):
                    click.echo("Open this link in a browser on any device:")
                    click.echo(f"\n{url}\n")

                def _read_code():
                    # Hidden like `gb secret` values: the code signs you in.
                    return click.prompt(
                        "Paste the verification code shown after sign-in",
                        type=str,
                        hide_input=True,
                    )

                user_login = auth_client.login_sso(
                    open_browser=_show_url, remote=True, read_code=_read_code
                )
            else:

                def _open_browser(url):
                    if click.confirm("Open the browser?", default=True):
                        webbrowser.open(url)
                    else:
                        click.echo(f"Open this link in the browser: {url}")
                    click.echo(
                        "Waiting for SSO authentication... "
                        "(if the browser runs on another machine, use --remote)"
                    )

                user_login = auth_client.login_sso(
                    open_browser=_open_browser, redirect_port=redirect_port
                )
            click.echo(f"Logged in as " + click.style(user_login, bold=True))
            click.echo("✅ SSO authentication is successful!")
        except click.exceptions.Abort:
            raise  # Ctrl-C/EOF at a prompt: click prints "Aborted!"
        except Exception as e:
            click.echo(f"\n{str_exc_chain(e)}", err=True)
            click.echo("❌ SSO authentication failed!", err=True)
            ctx.exit(1)
        return True

    # ---- gbserver API key flow ----
    if use_api_key:
        click.echo(f"🔒 {PROJECT_NAME} gbserver login")
        try:
            api_user = click.prompt("GBSERVER_API_USER", type=str)
            api_key = click.prompt(
                "GBSERVER_API_KEY", type=str, hide_input=True, confirmation_prompt=True
            )
            user_login = auth_client.login_gbserver(api_user, api_key)
            click.echo(f"Logged in as " + click.style(user_login, bold=True))
            click.echo("✅ gbserver authentication saved!")
        except Exception as e:
            click.echo(f"\n{str_exc_chain(e)}", err=True)
            click.echo("❌ gbserver authentication failed!", err=True)
            ctx.exit(1)
        return True

    # ---- GitHub flow (default) ----
    click.echo(f"🔒 {PROJECT_NAME} login")

    try:
        if token and token == "flag":
            new_token = click.prompt(
                "Please enter a GitHub token",
                type=str,
                hide_input=True,
                confirmation_prompt=True,
            )
            click.echo("Initiating GitHub Token verification")
            user_login = auth_client.login_github_with_token(new_token)

            click.echo(f"Logged in as " + click.style(user_login, bold=True))
        elif token and len(token) > 0:
            user_login = auth_client.login_github_with_token(token)

            click.echo(f"Logged in as " + click.style(user_login, bold=True))
        else:
            click.echo("(1/2) Initiating GitHub authorization")
            user_token = auth_client.github_token()

            runnable_browser = check_runnable_browser()

            click.echo(
                f"Open this link in the browser {'on your local environment' if not runnable_browser else ''}: {user_token.verification_uri}"
            )
            click.echo(
                f"and enter this code: " + click.style(user_token.user_code, bold=True)
            )

            if runnable_browser:
                answer = click.confirm("Open the browser?", True)

                if answer:
                    # https://docs.python.org/3/library/webbrowser.html
                    webbrowser.open(user_token.verification_uri)
                else:
                    click.echo(f"Waiting for device code verification...")
            else:
                click.echo(f"Waiting for device code verification...")

            user_login = auth_client.login_github(user_token.device_code)

            click.echo(f"(2/2) Logged in as " + click.style(user_login, bold=True))

        click.echo("✅ GitHub authentication is successful!")
        return True
    except GBServerHTTPError as e:
        click.echo(f"\n❌ github returned '{e.status_code} {e.detail}'", err=True)
    except ConnectionError:
        click.echo(
            f"\n❌ Error: Unable to connect to network. Please check network connection.",
            err=True,
        )
    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo("❌ GitHub authentication failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status
    return False


@cli.command("refresh")
@context_option
@click.option(
    "--format",
    "output_format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Response format: simple (default), json",
)
@click.pass_context
def refresh(ctx: click.Context, output_format: str):
    """Renew the SSO login now, using its refresh token."""
    import json

    from gbcli.utils.sso_auth import SSORefreshError, SSORefreshRejected
    from gbcli.utils.sso_refresh import NoRefreshToken

    def fail(reason: str, message: str) -> NoReturn:
        if output_format == "json":
            click.echo(
                json.dumps({"success": False, "reason": reason, "error": message})
            )
        else:
            click.echo(f"❌ Error: {message}", err=True)
        ctx.exit(1)

    relogin = "Run 'gb auth login --sso'."
    creds = GBCredentials()
    raw = "apikey" if cli_config().api_key_only else (creds.provider or "github")
    if raw != SSO_PROVIDER:
        fail(
            "not_sso",
            "'gb auth refresh' applies only to SSO logins (current provider: "
            f"{_INTERNAL_TO_DISPLAY.get(raw, raw)}).",
        )
    if not creds.check_sso_values():
        fail("not_logged_in", f"No SSO credentials found. {relogin}")
    try:
        id_token = GBClient.Auth().refresh_sso()
    except NoRefreshToken:
        fail(
            "no_refresh_token",
            "This SSO login has no refresh token (the SSO provider issued none, "
            f"or it was rejected earlier). {relogin}",
        )
    except SSORefreshRejected as e:
        fail("rejected", f"The SSO login can't be renewed: {e} {relogin}")
    except (SSORefreshError, ConfigLockException, OSError) as e:
        fail("failed", f"SSO refresh failed: {e}")

    login_name = GBCredentials().get("login", section=creds.sso_section) or ""
    click.echo(_refresh_success(output_format, login_name, id_token))


def _refresh_success(output_format: str, login_name: str, id_token: str) -> str:
    """``gb auth refresh``'s success output for the new *id_token*."""
    import json
    from datetime import datetime

    from gbcli.utils.context import server_url
    from gbcli.utils.sso_refresh import format_expiry, id_token_expiry

    exp = id_token_expiry(id_token)
    if output_format == "json":
        expires_at = (
            datetime.fromtimestamp(exp).astimezone().isoformat(timespec="seconds")
            if exp is not None
            else None
        )
        return json.dumps(
            {
                "success": True,
                "login": login_name,
                "server": server_url(),
                "expires_at": expires_at,
            }
        )
    valid = ""
    if exp is not None:
        minutes = max(int(exp - time.time()) // 60, 0)
        valid = (
            f"; valid until {format_expiry(exp)} ({minutes // 60}h{minutes % 60:02d}m)"
        )
    return f"✅ Refreshed SSO login for {login_name} on {server_url()}{valid}."


@cli.command("provider")
@context_option
@click.option(
    "--set",
    "set_provider",
    type=click.Choice(["github", "sso", "gbserver", "apikey"], case_sensitive=False),
    default=None,
    help="Set the default authentication provider (gbserver/apikey for API key).",
)
@click.pass_context
def provider(ctx, set_provider):
    """Show or change the default authentication provider."""
    creds = GBCredentials()

    if set_provider is None:
        # Show current provider
        if cli_config().api_key_only:
            raw = "apikey"
        else:
            raw = creds.provider or "github"
        display_name = _INTERNAL_TO_DISPLAY.get(raw, raw)
        login = _get_provider_login(creds, raw)
        click.echo(f"Provider: {display_name}")
        if login:
            click.echo(f"Login:    {login}")
        return

    # --set: switch provider
    internal = _PROVIDER_TO_INTERNAL[set_provider.lower()]

    # Verify credentials exist for the target provider
    if internal == SSO_PROVIDER and not creds.check_sso_values():
        click.echo(
            "Error: No SSO credentials found. Run 'auth login --sso' first.",
            err=True,
        )
        ctx.exit(1)
        return
    if internal == "github" and not _has_github_credentials(creds):
        click.echo(
            "Error: No GitHub credentials found. Run 'auth login' first.",
            err=True,
        )
        ctx.exit(1)
        return
    if internal == "apikey" and not creds.check_gbserver_values():
        click.echo(
            "Error: No gbserver credentials found. Run 'auth login --api-key' first.",
            err=True,
        )
        ctx.exit(1)
        return

    creds.set_provider(internal)
    creds.save()
    display_name = _INTERNAL_TO_DISPLAY.get(internal, internal)
    click.echo(f"Default provider set to: {display_name}")


def _get_provider_login(creds: GBCredentials, internal_provider: str) -> str:
    """Return the login name for the given internal provider, or empty string."""
    if internal_provider == SSO_PROVIDER:
        return creds.get("login", section=creds.sso_section) or ""
    if internal_provider == "github":
        return (
            creds.get("login", section=get_gh_credentials_section(github_domain()))
            or ""
        )
    if internal_provider == "apikey":
        return creds.get("login", section=creds.apikey_section) or ""
    return ""


def _has_github_credentials(creds: GBCredentials) -> bool:
    """Check if GitHub credentials exist (without network validation)."""
    gh_section = get_gh_credentials_section(github_domain())
    fields = [
        creds.get("token", section=gh_section),
        creds.get("login", section=gh_section),
        creds.get("email", section=gh_section),
    ]
    return all(val is not None for val in fields)
