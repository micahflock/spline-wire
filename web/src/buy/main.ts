// /buy/: the run's checkout button when this build has one (buy.ts), else the "no run is open" line.

import { buyState } from "./buy";

const state = buyState(import.meta.env.VITE_BUY_URL);
const open = document.getElementById("run-open")!, closed = document.getElementById("run-closed")!;
if (state.open) document.querySelector<HTMLAnchorElement>("#buy-button")!.href = state.href;
open.hidden = !state.open;
closed.hidden = state.open;
document.getElementById("build")!.textContent = `Spline Wire ${import.meta.env.APP_VERSION} · build ${import.meta.env.BUILD_ID}`;
