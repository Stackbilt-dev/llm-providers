using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [(name = "cache", worker = (
    compatibilityDate = "2026-12-08",
    modules = [(name = "worker-cache.mjs", esModule = embed "../node_modules/.cache/worker-cache.mjs")],
  ))],
);
