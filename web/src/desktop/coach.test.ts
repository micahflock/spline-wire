import { describe, expect, it } from "vitest";
import { coachSteps, type CoachInput } from "./coach";

const base: CoachInput = { phone: { device: "iPhone, Safari", here: true }, chain: null, presetPitch: 13, camera: false };
const states = (i: CoachInput) => Object.fromEntries(coachSteps(i).map((s) => [s.key, s.state]));

describe("coach", () => {
  it("asks for the phone's page first while it is closed", () => {
    const steps = coachSteps({ ...base, phone: { device: "iPhone, Safari", here: false }, chain: undefined });
    expect(steps.map((s) => s.state)).toEqual(["now", "todo", "todo", "todo"]);
    expect(steps[0]!.text).toBe("Paired with iPhone, Safari. On the phone, open the splinelink page that appeared when you scanned the code.");
    expect(steps[1]!.text).toContain("hasn't reported");
  });

  it("asks for the chain's card while the phone uses the design's numbers", () => {
    expect(states(base)).toEqual({ phone: "done", chain: "now", photo: "todo", curve: "todo" });
    expect(coachSteps(base)[1]!.text).toContain("splinelink is using the design pitch of 13 mm. Scan the chain's card with the phone");
  });

  it("ticks a calibrated chain and moves on to the photo", () => {
    const i = { ...base, chain: { pitch_mm: 12.94 } };
    expect(states(i)).toEqual({ phone: "done", chain: "done", photo: "now", curve: "todo" });
    expect(coachSteps(i)[1]!.text).toBe("Calibrated · pitch 12.94 mm.");
  });

  it("follows the camera: the photo is the step while it is open, chain or not", () => {
    const i = { ...base, camera: true };
    expect(states(i)).toEqual({ phone: "done", chain: "todo", photo: "now", curve: "todo" });
    expect(coachSteps(i)[2]!.text).toBe("Hold the phone over the chain at a slight angle. The phone takes the photo automatically.");
  });

  it("names a phone that hasn't said its name as the phone", () => {
    expect(coachSteps({ ...base, phone: { device: "", here: false } })[0]!.text).toMatch(/^Paired with the phone\./);
  });
});
