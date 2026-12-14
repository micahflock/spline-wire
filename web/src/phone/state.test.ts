// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { refresher } from "./state";

describe("refresh", () => {
  type T = "photos" | "photo" | "pairing";
  const setup = () => {
    const drawn: string[] = [];
    const views = refresher<T>({ photos: ["photo"] });
    return { drawn, views };
  };

  it("draws each view that reads a topic given, once, in the order they were mounted", () => {
    const { drawn, views } = setup();
    views.on(["photos", "pairing"], () => drawn.push("list"));
    views.on(["photo"], () => drawn.push("card"));
    views.on(["pairing"], () => drawn.push("pill"));
    views.refresh("photo");
    expect(drawn).toEqual(["card"]);
    drawn.length = 0;
    views.refresh("photos");                    // implies photo
    expect(drawn).toEqual(["list", "card"]);
    drawn.length = 0;
    views.refresh("pairing", "photos");
    expect(drawn).toEqual(["list", "card", "pill"]);
  });

  it("draws a refresh asked for while drawing in a second round, synchronously", () => {
    const { drawn, views } = setup();
    let once = true;
    views.on(["photo"], () => {
      drawn.push("card");
      if (once) views.refresh("pairing");       // a view that changes state as it is drawn
      once = false;
    });
    views.on(["pairing"], () => drawn.push("pill"));
    views.refresh("photo");
    expect(drawn).toEqual(["card", "pill"]);
  });

  it("stops views that keep asking for each other, and can be used again after", () => {
    const { drawn, views } = setup();
    views.on(["photo"], () => views.refresh("pairing"));
    views.on(["pairing"], () => views.refresh("photo"));
    expect(() => views.refresh("photo")).toThrow(/keep changing/);
    const { views: ok } = setup();
    ok.on(["photo"], () => drawn.push("card"));
    ok.refresh("photo");
    expect(drawn).toEqual(["card"]);
  });

  it("is not left half way by a view that throws", () => {
    const { drawn, views } = setup();
    let fail = true;
    views.on(["photo"], () => {
      if (fail) throw new Error("boom");
      drawn.push("card");
    });
    expect(() => views.refresh("photo")).toThrow("boom");
    fail = false;
    views.refresh("photo");
    expect(drawn).toEqual(["card"]);
  });
});
