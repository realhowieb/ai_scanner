// Trade plan settings (account size, risk per trade, max in one stock), kept on this device so
// the stock page's plan and the Journal's open risk use the same account size.
const KEY = "hsf.planPrefs";

export type PlanPrefs = { size: number; risk: number; maxPos: number };
export const DEFAULT_PLAN_PREFS: PlanPrefs = { size: 10_000, risk: 1, maxPos: 25 };

export function validPrefs(p: PlanPrefs): boolean {
  return Number.isFinite(p.size) && p.size >= 100 && p.size <= 1e9
    && Number.isFinite(p.risk) && p.risk > 0 && p.risk <= 10
    && Number.isFinite(p.maxPos) && p.maxPos > 0 && p.maxPos <= 100;
}

export function loadPlanPrefs(): PlanPrefs {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || "null") as Partial<PlanPrefs> | null;
    const p = { ...DEFAULT_PLAN_PREFS, ...(raw ?? {}) };
    return validPrefs(p) ? p : DEFAULT_PLAN_PREFS;
  } catch {
    return DEFAULT_PLAN_PREFS;
  }
}

export function savePlanPrefs(p: PlanPrefs): void {
  try {
    if (validPrefs(p)) localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    // private mode or storage full: the plan still works for this visit
  }
}
