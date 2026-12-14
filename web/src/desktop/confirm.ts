// The page's question before something that can't be undone (Delete, Unpair): the #confirm dialog in index.html.

import { $ } from "../ui/dom";

/** True if the person pressed `yes`. One question at a time (showModal throws on an open dialog): a second, asked
 * meanwhile, is declined. */
export function confirmBox(title: string, body: string, yes: string): Promise<boolean> {
  const d = $<HTMLDialogElement>("confirm");
  if (d.open) return Promise.resolve(false);
  $("confirm-title").textContent = title;
  $("confirm-body").textContent = body;
  $("confirm-yes").textContent = yes;
  d.returnValue = "";
  d.showModal();
  return new Promise((resolve) => d.addEventListener("close", () => resolve(d.returnValue === "yes"), { once: true }));
}
