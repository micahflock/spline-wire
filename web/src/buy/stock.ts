// How many chains are left, beside /buy/'s button: asked of the stock Worker (web/stock/), which asks Stripe. No answer,
// or one that isn't a count, shows nothing and leaves the button as it is.

/** Beside the button: "12 chains left", "Sold out". */
export const stockText = (left: number): string => left === 0 ? "Sold out" : left === 1 ? "1 chain left" : `${left} chains left`;

/** The count at `url`, or null when it can't be had. */
export async function stockLeft(url: string): Promise<number | null> {
  try {
    const res = await fetch(url);
    const left: unknown = res.ok ? await res.json() : null;
    return Number.isInteger(left) && (left as number) >= 0 ? (left as number) : null;
  } catch {
    return null;
  }
}
