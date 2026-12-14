// A small module worker that answers the live overlay's analyses with the
// TypeScript pipeline (live.ts), apart from the core worker, so the camera view
// coaches from its first frame whatever the core worker is doing. An analysis
// can take ~160 ms (focal length estimated, busy background), too long for the
// page's own thread. One method, analyse (live-client.ts, core/rpc.ts); a
// failure goes back as its message.

import { serve } from "../core/rpc";
import { specFromDict } from "./chain";
import { analyse } from "./live";
import type { LiveMethods } from "./live-client";

serve<LiveMethods>({
  analyse: (p) => analyse(p.points, p.diameters, [p.width, p.height], specFromDict(p.chain as unknown as Record<string, unknown>), p.focal_px),
}, (err) => (err instanceof Error ? err.message : String(err)));
