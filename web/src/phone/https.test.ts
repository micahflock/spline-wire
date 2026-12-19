import { describe, expect, it } from "vitest";
import { httpsAddress } from "./https";

describe("the page's https:// address for the camera's failure card", () => {
  it("offers the same page, path, query and #… kept", () => {
    expect(httpsAddress("http://splinelink.com/phone/")).toBe("https://splinelink.com/phone/");
    expect(httpsAddress("http://splinelink.com/phone/?debug#cal=abc")).toBe("https://splinelink.com/phone/?debug#cal=abc");
    expect(httpsAddress("http://splinelink.com:8080/phone/")).toBe("https://splinelink.com/phone/");
  });

  it("offers nothing on a page that is already https", () => {
    expect(httpsAddress("https://splinelink.com/phone/")).toBeNull();
  });

  it("offers nothing on a development server's address", () => {
    for (const href of ["http://192.168.1.20:5173/phone/", "http://localhost:5173/phone/", "http://mac.local:5173/phone/", "http://[::1]:5173/"]) {
      expect(httpsAddress(href)).toBeNull();
    }
  });

  it("offers nothing for an address it cannot read", () => {
    expect(httpsAddress("not an address")).toBeNull();
  });
});
