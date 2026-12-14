// The pages' toast: one line at the foot of the page for a moment, read out by screen readers (the
// element's role="status" and aria-live="polite", in the page's HTML), and on the phone often with one
// key, such as Undo. A new toast replaces the one shown and starts its own time; the key hides it.

import { el } from "./dom";

/** A key on the toast: `run` is called once it is pressed, after the toast is hidden. */
export interface ToastAction {
  label: string;
  run: () => void;
}

/** Shows `text` for `ms` (else the page's default), with the key `action` if given. */
export type Toast = (text: string, ms?: number, action?: ToastAction) => void;

export interface ToastLook {
  /** How long a toast stays, in ms, when the call doesn't say. */
  ms: number;
  /** The class that shows it (the page's CSS fades it in and out). It also has the class `act` while it has a key,
   * so that it takes taps only then. */
  shown: string;
}

/** The toast shown in `box`, the page's `#toast`. */
export function toaster(box: HTMLElement, look: ToastLook): Toast {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (text, ms = look.ms, action) => {
    box.textContent = text;
    box.classList.toggle("act", !!action);
    if (action) {
      const key = el("button", { type: "button", textContent: action.label });
      key.onclick = () => {
        box.classList.remove(look.shown);
        action.run();
      };
      box.append(" ", key);
    }
    box.classList.add(look.shown);
    clearTimeout(timer);
    timer = setTimeout(() => box.classList.remove(look.shown), ms);
  };
}
