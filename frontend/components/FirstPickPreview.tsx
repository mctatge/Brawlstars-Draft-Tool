"use client";

import { useEffect, useState } from "react";
import { recommend, type Brawler, type FirstPickReply, type PickRec, type RecommendBody } from "@/lib/api";

const percent = (rate: number) => `${Math.round(rate * 100)}%`;

export default function FirstPickPreview({ request, openingPicks, replies, replyOptions, brawlers, onPick }: {
  request: RecommendBody; openingPicks: PickRec[]; replies: FirstPickReply[];
  replyOptions: number[]; brawlers: Brawler[]; onPick: (id: number) => void;
}) {
  const opening = openingPicks[0];
  const [enemyId, setEnemyId] = useState<number | null>(replies[0]?.brawler_id ?? null);
  const [results, setResults] = useState<Record<number, PickRec[] | "error">>({});
  const result = enemyId == null ? undefined : results[enemyId];

  // The board unmounts this panel whenever its opening request changes. Within that opening,
  // selecting a previous opponent reuses the same personalized comparison.
  useEffect(() => {
    if (enemyId == null || result !== undefined) return;
    const controller = new AbortController();
    // Keep the opener’s conditional estimate even when this reply drops it out of the displayed list.
    recommend({ ...request, preview_first_pick_replies: false, their_team: [enemyId], top: brawlers.length }, controller.signal)
      .then(({ picks }) => {
        if (!controller.signal.aborted) setResults(prev => ({ ...prev, [enemyId]: picks }));
      })
      .catch(() => {
        if (!controller.signal.aborted) setResults(prev => ({ ...prev, [enemyId]: "error" }));
      });
    return () => controller.abort();
  }, [request, enemyId, result, brawlers.length]);

  const enemy = brawlers.find(b => b.id === enemyId);
  const suggested = replies.find(reply => reply.brawler_id === enemyId);
  const remaining = brawlers.filter(b => replyOptions.includes(b.id)
    && !replies.some(reply => reply.brawler_id === b.id)).sort((a, b) => a.name.localeCompare(b.name));
  const picks = Array.isArray(result) ? result : [];
  const best = picks[0];
  const before = suggested ? suggested.win_prob - suggested.delta : opening.win_prob;
  const after = suggested?.win_prob ?? picks.find(p => p.brawler_id === opening.brawler_id)?.win_prob;
  return (
    <section aria-label="First-pick counterpick preview" className="border-y border-[var(--line)] bg-[var(--panel2)] px-3 py-2.5 space-y-2">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h3 className="label" style={{ color: "var(--gold)" }}>Replies to {opening.name}</h3>
        <label className="flex items-center gap-2 text-xs text-[var(--muted)]">
          If they pick
          <select className="ctl max-w-40 border border-[var(--line-strong)] bg-[var(--panel)] pl-2 pr-7 py-1 text-xs text-[var(--text)]"
            value={enemyId ?? ""} onChange={e => setEnemyId(e.target.value ? Number(e.target.value) : null)}>
            {replies.length === 0 && <option value="">Choose opponent</option>}
            {replies.length > 0 && (
              <optgroup label={`Largest modeled drops for ${opening.name}`}>
                {replies.map(reply => <option key={reply.brawler_id} value={reply.brawler_id}>{reply.name}</option>)}
              </optgroup>
            )}
            <optgroup label="Other available opponents">
              {remaining.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}
            </optgroup>
          </select>
        </label>
      </div>
      {replies.length > 0 && (
        <div role="group" aria-label={`Largest modeled win-chance drops for ${opening.name}`} className="flex flex-wrap gap-1.5">
          {replies.map(reply => {
            const loss = Math.abs(reply.delta * 100).toFixed(1);
            return (
              <button key={reply.brawler_id} type="button" aria-pressed={enemyId === reply.brawler_id}
                aria-label={`Preview ${reply.name}, lowers ${opening.name}’s modeled win chance by ${loss} points`}
                className="border border-[var(--line)] px-1.5 py-1 text-xs aria-pressed:border-[var(--gold)]"
                onClick={() => setEnemyId(reply.brawler_id)}>
                {reply.name} <span className="mono text-[var(--muted)]">−{loss} pts</span>
              </button>
            );
          })}
        </div>
      )}
      {enemy && (
        <div aria-live="polite" aria-atomic="true" className="space-y-2">
          {before != null && after != null && (
            <p className="flex flex-wrap justify-between gap-x-2 text-xs">
              <span className="text-[var(--muted)]">{opening.name}’s modeled win chance</span>
              <span className="mono tabular-nums">{percent(before)} → {percent(after)}</span>
            </p>
          )}
          {best ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span>Top pick into {enemy.name} <span className="mono text-[var(--muted)]">· {percent(best.score)} score</span></span>
              <button type="button" className="mono border border-[var(--blue)] px-2 py-1 font-semibold text-[var(--text)] hover:bg-[var(--panel3)]"
                onClick={() => onPick(best.brawler_id)}>Pick {best.name}</button>
            </div>
          ) : result === "error" ? (
            <div className="flex items-center justify-between gap-2 text-xs text-[var(--muted)]">
              Comparison unavailable
              <button type="button" className="seg px-2 py-1" onClick={() => setResults(prev => {
                const next = { ...prev };
                delete next[enemy.id];
                return next;
              })}>Retry</button>
            </div>
          ) : (
            <p className="text-xs text-[var(--muted)]">{result ? "No eligible first picks." : `Comparing first picks into ${enemy.name}…`}</p>
          )}
          {picks.length > 1 && (
            <details className="text-xs">
              <summary className="w-fit cursor-pointer text-[var(--muted)]">Compare pick scores</summary>
              <table className="mt-2 w-full text-left tabular-nums">
                <thead className="text-[var(--muted)]"><tr>
                  <th scope="col">First pick</th><th scope="col" className="text-right">Open board</th>
                  <th scope="col" className="text-right">Into {enemy.name}</th>
                </tr></thead>
                <tbody>
                  {picks.slice(0, request.top).map(pick => {
                    const before = openingPicks.find(p => p.brawler_id === pick.brawler_id);
                    return <tr key={pick.brawler_id} className="border-t border-[var(--line)]">
                      <th scope="row" className="py-1 font-normal">{pick.name}</th>
                      <td className="text-right text-[var(--muted)]">{before ? percent(before.score) : `Outside top ${request.top}`}</td>
                      <td className="text-right">{percent(pick.score)}</td>
                    </tr>;
                  })}
                </tbody>
              </table>
            </details>
          )}
        </div>
      )}
    </section>
  );
}
