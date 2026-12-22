using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "gateway", worker = (
      compatibilityDate = "2026-12-08",
      modules = [(name = "worker-gateway.mjs", esModule = embed "../node_modules/.cache/worker-gateway.mjs")],
      globalOutbound = "upstream",
    )),
    (name = "upstream", worker = (
      compatibilityDate = "2026-12-08",
      modules = [(name = "worker-gateway-upstream.mjs", esModule = embed "worker-gateway-upstream.mjs")],
    )),
  ],
);
