import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { JsonLd } from "@/components/JsonLd";
import { MarketDayView } from "@/features/MarketDayPage";
import { longDay } from "@/lib/format";
import { OG_IMAGE, siteOrigin } from "@/lib/seo";
import { loadMarketDay } from "@/server/publicMarketDay";

type Props = { params: Promise<{ day: string }> };

export const dynamic = "force-dynamic";

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { page: p } = await loadMarketDay((await params).day);
  if (!p) return { title: "Market day not found", robots: { index: false, follow: false } };
  const title = `Stock setups for ${longDay(p.day)}`;
  const names = p.setups.map((s) => `${s.name} (${s.count})`).join(", ");
  const done = p.matured ? ` 5-day results: ${p.beat_spy} beat SPY, ${p.trailed_spy} trailed.` : " 5-day results fill in as each pick finishes.";
  const description = `${p.stocks} stocks flagged by HSF's rules-based setups: ${names}.${done} Losers included.`.slice(0, 300);
  const path = `/market/${p.day}`;
  return {
    title: { absolute: `${title} · HSFinest.com` }, description,
    alternates: { canonical: path },
    openGraph: { type: "article", siteName: "HSFinest.com", title, description, url: path, images: [OG_IMAGE] },
    twitter: { card: "summary_large_image", title, description, images: [OG_IMAGE] },
  };
}

export default async function Page({ params }: Props) {
  const { page: p, missing } = await loadMarketDay((await params).day);
  if (missing) notFound();
  const origin = siteOrigin();
  return (
    <>
      {p && (
        <JsonLd data={{
          "@context": "https://schema.org",
          "@type": "BreadcrumbList",
          itemListElement: [
            { "@type": "ListItem", position: 1, name: "Market days", item: `${origin}/market` },
            { "@type": "ListItem", position: 2, name: longDay(p.day), item: `${origin}/market/${p.day}` },
          ],
        }} />
      )}
      <MarketDayView page={p} />
    </>
  );
}
