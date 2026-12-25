import type { Metadata } from "next";
import { notFound, permanentRedirect } from "next/navigation";

import { JsonLd } from "@/components/JsonLd";
import { TickerPageView } from "@/features/TickerPage";
import { pct, price } from "@/lib/format";
import { OG_IMAGE, siteOrigin } from "@/lib/seo";
import { loadTickerPage } from "@/server/publicTicker";

type Props = { params: Promise<{ ticker: string }> };

// Signed-in visitors never see this: the proxy sends /ticker/X to /stocks/X for them.
export const dynamic = "force-dynamic";

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { page: p } = await loadTickerPage((await params).ticker);
  if (!p) return { title: "Stock not found", robots: { index: false, follow: false } };
  const setups = p.matched.map((m) => m.name);
  const title = `${p.ticker}${p.name ? ` (${p.name})` : ""} stock setups and track record`;
  const move = p.price != null ? `${p.ticker} ${price(p.price)} (${pct(p.change_pct)}). ` : "";
  const today = setups.length ? `Matches ${setups.join(" and ")} on the latest scan, with every rule checked. ` : "";
  const past = p.own.picks ? `${p.own.picks} past setup${p.own.picks === 1 ? "" : "s"} with 5-day results, losers included.` : "How HSF's rules-based setups check it each scan.";
  const description = `${move}${today}${past}`.slice(0, 300);
  const path = `/ticker/${p.ticker}`;
  return {
    title: { absolute: `${title} · HSFinest.com` }, description,
    alternates: { canonical: path },
    robots: p.indexable ? { index: true, follow: true } : { index: false, follow: true },
    openGraph: { type: "website", siteName: "HSFinest.com", title, description, url: path, images: [OG_IMAGE] },
    twitter: { card: "summary_large_image", title, description, images: [OG_IMAGE] },
  };
}

export default async function Page({ params }: Props) {
  const raw = (await params).ticker;
  const { page: p, missing } = await loadTickerPage(raw);
  if (missing) notFound();
  // One address per stock: /ticker/nvda -> /ticker/NVDA.
  if (p && raw !== p.ticker) permanentRedirect(`/ticker/${p.ticker}`);
  const origin = siteOrigin();
  return (
    <>
      {p && (
        <JsonLd data={{
          "@context": "https://schema.org",
          "@type": "BreadcrumbList",
          itemListElement: [
            { "@type": "ListItem", position: 1, name: "Stocks", item: `${origin}/ticker` },
            { "@type": "ListItem", position: 2, name: p.ticker, item: `${origin}/ticker/${p.ticker}` },
          ],
        }} />
      )}
      <TickerPageView page={p} missing={missing} asked={(() => { try { return decodeURIComponent(raw).toUpperCase().slice(0, 10); } catch { return ""; } })()} />
    </>
  );
}
