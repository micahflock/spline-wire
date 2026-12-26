// Why the camera view shows no picture, in words: the card in its place (phone/camera-view.ts), with the other ways
// to a photo under it.

export interface Failure {
  title: string;
  text: string;
  /** There is no camera at all: the system camera would find none either, and is not offered. */
  none?: boolean;
}

/** The page can't ask for the camera: opened over plain http, or in a browser that gives websites none (most often
 * one inside another app). */
export function noCameraApi(secure: boolean): Failure {
  return secure
    ? { title: "This browser doesn't let websites use the camera.", text: "The page may be open inside another app. Open it in Safari or Chrome instead." }
    : { title: "This page can't use the camera here.", text: "The camera works only on the website's https:// address." };
}

/** The camera asked for, and refused or not opened: getUserMedia's error. */
export function cameraError(e: Error | null): Failure {
  switch (e?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return {
        title: "splinelink doesn't have permission to use the camera.",
        text: "On iPhone, tap the aA button in the address bar, then Website Settings, then Camera. On Android, tap the icon to the left of the address, then Permissions, then Camera. If this page is open inside another app, open it in Safari or Chrome instead.",
      };
    // A computer without one, or a browser that hides it.
    case "NotFoundError":
    case "OverconstrainedError":
      return { title: "No camera was found.", text: "This device has no camera that splinelink can use. Upload a photo of the chain instead.", none: true };
    default:
      return { title: "The camera couldn't be opened.", text: `${e?.name ?? "Error"}: ${e?.message ?? ""}. Another app may be using the camera.` };
  }
}

/** The camera asked for WAITING_MS ago, and no answer yet: not a failure, since the view opens if one comes.
 * `allowed`: the browser has let the page use the camera before, so it is not asking the person. */
export function noAnswerYet(allowed: boolean): Failure {
  return allowed
    ? { title: "The camera is taking a long time to start.", text: "The camera view opens as soon as the camera starts. Another app may be using the camera." }
    : { title: "Waiting for permission to use the camera.", text: "If the browser asks to use the camera, allow it, and the camera view opens. If it doesn't ask, another app may be using the camera." };
}

/** The chain's design could not be fetched (CameraDeps.chain): the view has nothing to look for. */
export const NO_CHAIN: Failure = {
  title: "The chain's details couldn't be loaded.",
  text: "Check the connection, then close this and tap Scan again.",
};

/** The live analysis fails every time (overlay/session.ts FAILING): its worker can't be loaded. */
export const NO_ANALYSIS: Failure = {
  title: "The camera view stopped working.",
  text: "Part of splinelink couldn't be loaded. Check the connection, then reload the page.",
};

/** How long the camera may take to answer before the card says so, ms: nothing shows meanwhile but the Scan key
 * starting. Not measured: longer than a person takes to read and answer the browser's prompt, which covers the card. */
export const WAITING_MS = 8000;
