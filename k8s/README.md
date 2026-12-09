# Deploying granite.build to a cluster

## Build the gbserver image

The image build reads `ARTIFACTORY_USER` and `ARTIFACTORY_API_KEY` (passed as build args):

```
export ARTIFACTORY_USER=...
export ARTIFACTORY_API_KEY=...
```

Build a `linux/x86_64` image from any machine (e.g. Apple silicon):
```
make imagex
```

On `linux/x86_64`, a regular build works too:
```
make image
```

## Push the image

Tag the image and push it to any registry the target cluster can pull from (give the cluster a pull
secret if the registry is private):
```
docker tag gbserver:<tag> <registry>/<repo>/gbserver:<tag>
docker push <registry>/<repo>/gbserver:<tag>
```

## Deploy

Deployments use the Helm chart in [chart/](chart/README.md), with each deployment's values file kept
outside this repo.
