// /buy/'s one decision: whether a run is open. The checkout's address comes from the build
// (VITE_BUY_URL, from the repository variable BUY_URL in deploy.yml): a run's checkout link,
// which holds the price, the run's size and its ship date, so none of them is in this code.
// No address, or one that isn't https, and the page says no run is open.

export type BuyState = { open: true; href: string } | { open: false };

export function buyState(built: string | undefined): BuyState {
  const text = (built ?? "").trim();
  if (text === "") return { open: false };
  try {
    const u = new URL(text);
    return u.protocol === "https:" ? { open: true, href: u.href } : { open: false };
  } catch {
    return { open: false };
  }
}
