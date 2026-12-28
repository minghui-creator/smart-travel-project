import React, { useState } from 'react';
import { CalendarDays, Check, Edit3, Plus, Trash2 } from 'lucide-react';
import { TripOutline } from '../types/travel';

interface Props {
  outline: TripOutline;
  message: string;
  onApprove: (updatedOutline: TripOutline) => void;
  disabled: boolean;
}

export const HitlOutlineEditor: React.FC<Props> = ({
  outline,
  message,
  onApprove,
  disabled,
}) => {
  const [draft, setDraft] = useState<TripOutline>(() => JSON.parse(JSON.stringify(outline)));
  const [newPoiInputs, setNewPoiInputs] = useState<Record<number, string>>({});

  const updateDayTheme = (dayIndex: number, theme: string) => {
    setDraft((prev) => ({
      ...prev,
      daily_outlines: prev.daily_outlines.map((d) =>
        d.day_index === dayIndex ? { ...d, theme } : d,
      ),
    }));
  };

  const removePoi = (dayIndex: number, poi: string) => {
    setDraft((prev) => ({
      ...prev,
      daily_outlines: prev.daily_outlines.map((d) =>
        d.day_index === dayIndex
          ? { ...d, candidate_pois: d.candidate_pois.filter((p) => p !== poi) }
          : d,
      ),
    }));
  };

  const addPoi = (dayIndex: number) => {
    const val = (newPoiInputs[dayIndex] || '').trim();
    if (!val) return;
    setDraft((prev) => ({
      ...prev,
      daily_outlines: prev.daily_outlines.map((d) =>
        d.day_index === dayIndex && !d.candidate_pois.includes(val)
          ? { ...d, candidate_pois: [...d.candidate_pois, val] }
          : d,
      ),
    }));
    setNewPoiInputs((prev) => ({ ...prev, [dayIndex]: '' }));
  };

  return (
    <div className="bg-teal-50/60 border-2 border-teal-400 rounded-xl p-5 shadow-sm">
      <div className="flex items-start justify-between gap-3 mb-4">
        <div className="flex items-start gap-3">
          <div className="p-2 bg-teal-100 text-teal-700 rounded-lg">
            <Edit3 className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-bold text-slate-900">
                人工确认点 #2 · 行程大纲在线编辑与断点续跑 (LangGraph interrupt)
              </h3>
              <span className="text-[11px] bg-teal-200/80 text-teal-900 px-2 py-0.5 rounded-full font-medium">
                支持增删景点与调预算
              </span>
            </div>
            <p className="text-xs text-slate-600 mt-0.5">{message}</p>
          </div>
        </div>

        <div className="flex items-center gap-2 bg-white px-3 py-1.5 rounded-lg border border-teal-200 shrink-0">
          <span className="text-xs text-slate-600">总预算上限 (元):</span>
          <input
            type="number"
            value={draft.budget_target_cny}
            onChange={(e) =>
              setDraft((prev) => ({ ...prev, budget_target_cny: Number(e.target.value) || 500 }))
            }
            className="w-20 text-xs font-bold text-teal-800 border-b border-teal-300 focus:outline-none text-right"
          />
        </div>
      </div>

      <div className="text-xs text-slate-600 bg-white/80 rounded-lg px-3 py-2 border border-teal-100 mb-3">
        <strong>规划策略：</strong>
        {draft.planning_rationale}
      </div>

      <div className="space-y-3">
        {draft.daily_outlines.map((day) => (
          <div key={day.day_index} className="bg-white rounded-lg p-3.5 border border-slate-200">
            <div className="flex items-center justify-between gap-3 mb-2">
              <div className="flex items-center gap-2 flex-1">
                <CalendarDays className="w-4 h-4 text-teal-600 shrink-0" />
                <span className="text-xs font-semibold text-teal-700 shrink-0">
                  {day.date_str} ({day.weekday_cn})
                </span>
                <input
                  type="text"
                  value={day.theme}
                  onChange={(e) => updateDayTheme(day.day_index, e.target.value)}
                  className="flex-1 text-xs font-semibold text-slate-800 px-2 py-1 rounded border border-slate-200 focus:border-teal-500 focus:outline-none"
                />
              </div>
              <span className="text-[11px] text-slate-500 shrink-0">
                上限 ≤ {day.max_active_hours}h
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5 mt-2">
              {day.candidate_pois.map((poi) => (
                <span
                  key={poi}
                  className="inline-flex items-center gap-1 bg-slate-100 text-slate-800 text-xs px-2.5 py-1 rounded-md border border-slate-200"
                >
                  {poi}
                  <button
                    type="button"
                    onClick={() => removePoi(day.day_index, poi)}
                    className="text-slate-400 hover:text-rose-600"
                    title="移除该候选点"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </span>
              ))}

              <div className="inline-flex items-center gap-1">
                <input
                  type="text"
                  value={newPoiInputs[day.day_index] || ''}
                  onChange={(e) =>
                    setNewPoiInputs((prev) => ({ ...prev, [day.day_index]: e.target.value }))
                  }
                  onKeyDown={(e) => e.key === 'Enter' && addPoi(day.day_index)}
                  placeholder="+ 添加景点..."
                  className="w-28 text-xs px-2 py-1 rounded border border-dashed border-slate-300 focus:border-teal-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => addPoi(day.day_index)}
                  className="p-1 text-teal-600 hover:bg-teal-50 rounded"
                >
                  <Plus className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
            {day.notes && <p className="text-[11px] text-slate-500 mt-2">提示：{day.notes}</p>}
          </div>
        ))}
      </div>

      <div className="mt-4 flex items-center justify-end gap-3">
        <button
          type="button"
          disabled={disabled}
          onClick={() => onApprove(draft)}
          className="inline-flex items-center gap-2 bg-teal-600 hover:bg-teal-700 disabled:opacity-50 text-white text-xs font-semibold px-5 py-2.5 rounded-lg shadow-sm transition"
        >
          <Check className="w-4 h-4" />
          确认大纲，启动 MCP + Agentic RAG 并行检索与约束校验
        </button>
      </div>
    </div>
  );
};
