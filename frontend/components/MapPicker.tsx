"use client";

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from "react";
import type { GameMap } from "@/lib/api";

type MapPickerProps = {
  maps: GameMap[];
  selected: GameMap | null;
  modeIcons: Record<string, string>;
  onSelect: (id: number) => void;
};

export default function MapPicker({ maps, selected, modeIcons, onSelect }: MapPickerProps) {
  // A null query closes the list. An empty query shows the full rotation.
  const [query, setQuery] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<number | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const listId = useId();
  const open = query !== null;
  const sorted = useMemo(() => [...maps].sort((a, b) =>
    a.mode.localeCompare(b.mode) || a.name.localeCompare(b.name)), [maps]);
  const term = query?.trim().toLowerCase() ?? "";
  const matches = sorted.filter((map) =>
    map.name.toLowerCase().includes(term) || map.mode.toLowerCase().includes(term));
  const active = matches.find((map) => map.id === activeId) ?? matches[0];

  function openList() {
    if (open) return;
    setActiveId(selected?.id ?? null);
    setQuery("");
  }

  function choose(map: GameMap) {
    onSelect(map.id);
    setQuery(null);
  }

  function handleKey(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Escape" && open) {
      event.preventDefault();
      setQuery(null);
    } else if (event.key === "Enter" && open) {
      event.preventDefault();
      if (active) choose(active);
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!open) return openList();
      const index = matches.indexOf(active);
      const next = event.key === "ArrowDown" ? index + 1 : index - 1;
      setActiveId(matches[Math.max(0, Math.min(matches.length - 1, next))]?.id ?? null);
    }
  }

  useEffect(() => {
    if (!open) return;
    function dismissOutside(event: PointerEvent) {
      if (event.target instanceof Node && !root.current?.contains(event.target)) setQuery(null);
    }
    document.addEventListener("pointerdown", dismissOutside);
    return () => document.removeEventListener("pointerdown", dismissOutside);
  }, [open]);

  useEffect(() => {
    const menu = list.current;
    const row = document.getElementById(`${listId}-${active?.id}`);
    if (!open || !menu || !row) return;
    // Scroll only the results, keeping the draft board in place.
    if (row.offsetTop < menu.scrollTop) menu.scrollTop = row.offsetTop;
    else if (row.offsetTop + row.offsetHeight > menu.scrollTop + menu.clientHeight)
      menu.scrollTop = row.offsetTop + row.offsetHeight - menu.clientHeight;
  }, [open, active?.id, term, listId]);

  const selectedIcon = selected && modeIcons[selected.mode];
  return (
    <div ref={root} className="relative w-60 max-w-full min-w-0"
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setQuery(null);
      }}>
      <div className="flex h-9 items-center rounded-lg border border-[var(--line-strong)] bg-[#191c24] hover:border-[#536171] focus-within:border-[#65b3e7] focus-within:ring-1 focus-within:ring-[#65b3e7]">
        {!open && selectedIcon && (
          <img src={selectedIcon} alt="" width={20} height={20}
            className="pointer-events-none absolute left-3 size-5 object-contain" />
        )}
        <input ref={input} type="text" role="combobox" aria-label="Search maps" aria-autocomplete="list"
          aria-expanded={open} aria-controls={open ? listId : undefined}
          aria-activedescendant={open && active ? `${listId}-${active.id}` : undefined}
          autoComplete="off" autoCapitalize="none" spellCheck={false} enterKeyHint="go"
          placeholder={open ? "Search maps…" : selected?.name ?? "Select a map"}
          value={query ?? ""} onFocus={openList} onClick={openList} onKeyDown={handleKey}
          onChange={(event) => { setQuery(event.target.value); setActiveId(null); }}
          className={`h-full min-w-0 flex-1 bg-transparent text-base sm:text-[15px] outline-none ${!open && selectedIcon ? "pl-10" : "pl-3"} ${open ? "placeholder:text-[var(--muted)]" : "placeholder:text-[var(--text)]"}`} />
        <button type="button" tabIndex={-1} aria-label={open ? "Close map list" : "Open map list"}
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => {
            if (open) setQuery(null);
            else { input.current?.focus(); openList(); }
          }}
          className="grid h-full w-9 shrink-0 cursor-pointer place-items-center text-[#65b3e7]">
          <svg aria-hidden="true" width="14" height="10" viewBox="0 0 14 10" fill="none">
            <path d="m2 3 5 5 5-5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </button>
      </div>
      {open && (
        <div className="absolute inset-x-0 top-full z-50 mt-1 overflow-hidden rounded-lg border border-[var(--line-strong)] bg-[#191c24] shadow-xl">
          <ul ref={list} id={listId} role="listbox" aria-label="Ranked maps"
            className="relative max-h-[min(300px,42dvh)] overflow-y-auto overscroll-contain">
            {matches.map((map) => (
              <li key={map.id} id={`${listId}-${map.id}`} role="option" aria-selected={map.id === selected?.id}
                title={map.mode} onMouseDown={(event) => event.preventDefault()} onClick={() => choose(map)}
                className={`flex min-h-10 cursor-pointer items-center gap-2.5 px-3 py-1.5 text-[15px] hover:bg-[#252936] ${map.id === active?.id ? "bg-[#2a3040]" : ""}`}>
                {modeIcons[map.mode] && (
                  <img src={modeIcons[map.mode]} alt="" width={22} height={22} className="size-[22px] shrink-0 object-contain" />
                )}
                <span>{map.name}<span className="sr-only"> · {map.mode}</span></span>
              </li>
            ))}
          </ul>
          {matches.length === 0 && <p role="status" className="px-3 py-3 text-sm text-[var(--muted)]">No maps found</p>}
        </div>
      )}
    </div>
  );
}
