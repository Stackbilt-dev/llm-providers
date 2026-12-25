using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "test", worker = (
      compatibilityDate = "2026-12-08",
      modules = [(name = "worker-concurrency.mjs", esModule = embed "../node_modules/.cache/worker-concurrency.mjs")],
      bindings = [(name = "APP", service = (name = "app", entrypoint = "app"))],
    )),
    (name = "app", worker = (
      compatibilityDate = "2026-12-08",
      modules = [(name = "worker-concurrency.mjs", esModule = embed "../node_modules/.cache/worker-concurrency.mjs")],
      bindings = [(name = "MODEL", service = (name = "app", entrypoint = "model"))],
    )),
  ],
);
