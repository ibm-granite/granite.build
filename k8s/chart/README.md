# Deploy granite.build

A Helm chart for deploying the granite.build server to Kubernetes or OpenShift.

## Install, upgrade and delete

`values.yaml` is a generic base that holds no deployment's values. Each deployment keeps its own
values file (here `my-values.yaml`) outside this repo and passes it after the base:

```
export LLMB_RELEASE_NAME=<release>      # e.g. dev; becomes .Release.Name
export LLMB_NAMESPACE=<namespace>
cd k8s/chart

helm install --namespace $LLMB_NAMESPACE --name-template=$LLMB_RELEASE_NAME --values values.yaml --values my-values.yaml .
helm upgrade --namespace $LLMB_NAMESPACE --values values.yaml --values my-values.yaml $LLMB_RELEASE_NAME .
helm ls --namespace $LLMB_NAMESPACE
helm delete --namespace $LLMB_NAMESPACE $LLMB_RELEASE_NAME
```

## What the values file sets

- The image (`deployments.image`), pull secrets, hosts (`ingresses` / `routes`) and storage classes:
  the empty strings in `values.yaml` are placeholders for it.
- The server's [deployment settings](../../docs/configuration/deployment.md), under
  `deploymentSettings:`. Every gbserver component receives them as env; a component's own `env` wins,
  and empty values are skipped. Build-runner pods get them from the server.
- The main secret (below). Never commit a values file that holds raw secret values.

## Release name

Resource names include `.Release.Name`, so several releases can share a namespace. A release name must
be a valid DNS label (no dots or underscores). Routes and ingresses take a fixed host from the values
file, so give each release its own host.

## Secrets

By default the chart defines the main secret per release (`llmbuild-secret-<release>`). To use an
existing secret instead, set `secrets.mainSecretName`.

The templates mount these keys of the main secret by fixed names:
- `runner-kube-config`: the kubeconfig `build-watch` uses to launch build-runner jobs.
- `id_ed25519`, `id_ed25519.pub`, `ssh-config`, `known_hosts`: the SSH material for git access.

### Database CA certificate

For a PostgreSQL server signed by a private CA, put the CA certificate in the main secret and set
`secrets.dbCaCertKey` to its key. Every component and build runner then mounts it as `/app/<key>`
(`GBSERVER_SQL_SSLROOT_CERT_FILE`) and connects with `sslmode=verify-full`. Unset (the default), nothing is mounted. For a RabbitMQ
broker on a private CA, also set `GBSERVER_RABBITMQ_TLS_VERIFY: /app/<key>` in
`deployments.restServer.env`.

### Build-runner kubeconfig

The kubeconfig authenticates as the release's service account,
`granite-dot-build-svc-acc-<release>`, which the chart creates:

```yaml
apiVersion: v1
kind: Config
clusters:
- cluster:
    server: https://<cluster API server>
  name: cluster
contexts:
- context:
    cluster: cluster
    namespace: <namespace>
    user: granite-dot-build-svc-acc-<release>
  name: build-runner
current-context: build-runner
users:
- name: granite-dot-build-svc-acc-<release>
  user:
    token: <token>
```

The service account exists only after the first install, so setting this up takes two passes:
1. Install the release.
2. Create a token, e.g.
   `kubectl create token granite-dot-build-svc-acc-$LLMB_RELEASE_NAME --duration=8760h --namespace $LLMB_NAMESPACE`.
3. Put the kubeconfig in the main secret under `runner-kube-config`, then restart `build-watch`.

## Persistent volume claims

`build-watch` mounts a per-release PVC (`gb-buildws-pvc-<release>`) as large scratch space; its
content need not survive.
- `helm delete` deletes it; `helm upgrade` keeps it unless its definition changes.
- Some PVC fields are immutable, so an upgrade that changes them fails. Delete the PVC and upgrade
  again.

## Backend and compute clusters

The same templates serve the cluster running the server (`rest-server`, `build-watch`, build runners)
and a cluster running only workloads. `generateResourcesForLLMBBackendCluster` in `values.yaml`
selects which resources are generated. A workload cluster can also get a shared volume
(`pvcs.workloadReadWrite`: off by default, claim `gb-workload-rw` unless `name` is set). Helm
keeps it on upgrade and uninstall.

## Upgrading

Breaking chart changes and their upgrade steps are in [`CHANGELOG.md`](../../CHANGELOG.md).
