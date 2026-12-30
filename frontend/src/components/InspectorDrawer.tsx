import React, { useEffect } from 'react';
import {
  AlertTriangle,
  BookOpenCheck,
  CheckCircle2,
  Database,
  History,
  Play,
  ShieldCheck,
  X,
} from 'lucide-react';
import {
  CheckpointItem,
  EvidenceItem,
  NodeTraceSpan,
  ValidationReport,
} from '../types/travel';

interface Props {
  activeTab: 'validation' | 'citations' | 'checkpoints';
  setActiveTab: (tab: 'validation' | 'citations' | 'checkpoints') => void;
  validation: ValidationReport | null;
  evidences: EvidenceItem[];
  highlightedCitation: number | null;
  traces: NodeTraceSpan[];
  checkpoints: CheckpointItem[];
  onReplayCheckpoint: (checkpointId: string) => void;
  isStreaming: boolean;
  onClose?: () => void;
}

const SOURCE_LABELS: Record<string, { label: string; cls: string }> = {
  amap_poi: { label: '高德 POI MCP', cls: 'bg-emerald-100 text-emerald-800' },
  amap_route: { label: '高德路径 MCP', cls: 'bg-sky-100 text-sky-800' },
  weather: { label: '天气预报 MCP', cls: 'bg-amber-100 text-amber-800' },
  ticket: { label: '高铁票务 MCP', cls: 'bg-indigo-100 text-indigo-800' },
  rag_kb: { label: '攻略库 RAG 重排', cls: 'bg-purple-100 text-purple-800' },
};

const COST_LABELS: Record<string, string> = {
  intercity_transport: '城际大交通',
  accommodation: '酒店住宿',
  tickets: '景点门票',
  intra_city_transit: '市内交通',
  dining: '餐饮美食',
};

export const InspectorDrawer: React.FC<Props> = ({
  activeTab,
  setActiveTab,
  validation,
  evidences,
  highlightedCitation,
  traces,
  checkpoints,
  onReplayCheckpoint,
  isStreaming,
  onClose,
}) => {
  const sortedEvidences = [...evidences].sort((a, b) => a.citation_index - b.citation_index);

  useEffect(() => {
    if (activeTab === 'citations' && highlightedCitation !== null) {
      const el = document.getElementById(`evidence-card-${highlightedCitation}`);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }
  }, [activeTab, highlightedCitation]);

  return (
    <aside className="w-80 xl:w-96 max-w-[92vw] bg-white border-l border-slate-200 flex flex-col h-full shrink-0">
      <div className="flex items-center border-b border-slate-200 bg-slate-50 p-1 gap-1">
        <div className="grid grid-cols-3 flex-1 min-w-0 gap-1">
          <button
            type="button"
            onClick={() => setActiveTab('validation')}
            className={`flex items-center justify-center gap-1 py-2 px-1 text-xs font-semibold rounded-lg transition truncate ${
              activeTab === 'validation'
                ? 'bg-white text-teal-700 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">约束校验</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('citations')}
            className={`flex items-center justify-center gap-1 py-2 px-1 text-xs font-semibold rounded-lg transition truncate ${
              activeTab === 'citations'
                ? 'bg-white text-teal-700 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <BookOpenCheck className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">溯源 ({sortedEvidences.length})</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('checkpoints')}
            className={`flex items-center justify-center gap-1 py-2 px-1 text-xs font-semibold rounded-lg transition truncate ${
              activeTab === 'checkpoints'
                ? 'bg-white text-teal-700 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <History className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">断点回放</span>
          </button>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-200/70 transition shrink-0"
            title="收起侧栏"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {activeTab === 'validation' && (
          <>
            {!validation ? (
              <div className="text-center py-14 text-xs text-slate-400">
                完成并行检索后，代码校验器将在此展示预算、开放时间、闭馆日与证据溯源核验报告
              </div>
            ) : (
              <>
                <div
                  className={`p-3.5 rounded-xl border ${
                    validation.passed
                      ? 'bg-emerald-50 border-emerald-200'
                      : 'bg-amber-50 border-amber-200'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    {validation.passed ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                    ) : (
                      <AlertTriangle className="w-4 h-4 text-amber-600" />
                    )}
                    <span className="text-xs font-bold text-slate-900">
                      {validation.passed
                        ? '确定性代码校验器：全部硬约束通过'
                        : '存在约束告警（已触发重搜收敛）'}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 mt-3">
                    <div className="bg-white rounded-lg p-2 border border-slate-100 text-center">
                      <div className="text-[10px] text-slate-500">约束满足率</div>
                      <div className="text-sm font-bold text-emerald-700">
                        {(validation.constraint_satisfaction_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="bg-white rounded-lg p-2 border border-slate-100 text-center">
                      <div className="text-[10px] text-slate-500">引用准确率</div>
                      <div className="text-sm font-bold text-teal-700">
                        {(validation.citation_accuracy_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="bg-white rounded-lg p-2 border border-slate-100 text-center">
                      <div className="text-[10px] text-slate-500">编造 POI 率</div>
                      <div className="text-sm font-bold text-slate-800">
                        {(validation.ungrounded_poi_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                </div>

                {/* Budget breakdown */}
                <div className="bg-slate-50 rounded-xl p-3.5 border border-slate-200">
                  <div className="flex items-center justify-between text-xs font-semibold text-slate-800 mb-2">
                    <span>预算硬约束核算</span>
                    <span>
                      {validation.total_estimated_cost_cny} / {validation.budget_limit_cny} 元
                    </span>
                  </div>
                  <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden mb-3">
                    <div
                      className={`h-full rounded-full ${
                        validation.total_estimated_cost_cny <= validation.budget_limit_cny
                          ? 'bg-teal-600'
                          : 'bg-rose-500'
                      }`}
                      style={{
                        width: `${Math.min(
                          100,
                          (validation.total_estimated_cost_cny /
                            Math.max(1, validation.budget_limit_cny)) *
                            100,
                        )}%`,
                      }}
                    />
                  </div>
                  <div className="space-y-1.5">
                    {Object.entries(validation.cost_breakdown).map(([k, val]) => (
                      <div key={k} className="flex justify-between text-xs text-slate-600">
                        <span>{COST_LABELS[k] || k}</span>
                        <span className="font-mono font-medium text-slate-800">{val} 元</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Daily duration vs pace limit */}
                <div className="bg-slate-50 rounded-xl p-3.5 border border-slate-200">
                  <div className="text-xs font-semibold text-slate-800 mb-2">
                    每日游玩+交通耗时校验（上限 {validation.pace_limit_minutes} 分钟）
                  </div>
                  <div className="space-y-2">
                    {Object.entries(validation.daily_active_minutes).map(([day, mins]) => (
                      <div key={day}>
                        <div className="flex justify-between text-[11px] text-slate-600 mb-0.5">
                          <span>Day {day}</span>
                          <span className="font-mono">
                            {mins} / {validation.pace_limit_minutes} min (
                            {(mins / 60).toFixed(1)}h)
                          </span>
                        </div>
                        <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
                          <div
                            className={`h-full ${
                              mins <= validation.pace_limit_minutes
                                ? 'bg-emerald-500'
                                : 'bg-rose-500'
                            }`}
                            style={{
                              width: `${Math.min(
                                100,
                                (mins / Math.max(1, validation.pace_limit_minutes)) * 100,
                              )}%`,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {validation.violations.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-rose-700">告警与修复建议</div>
                    {validation.violations.map((v, idx) => (
                      <div
                        key={idx}
                        className="p-2.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900"
                      >
                        <div className="font-semibold">[{v.code}] {v.message}</div>
                        <div className="text-[11px] text-rose-700 mt-1">修复：{v.suggested_fix}</div>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </>
        )}

        {activeTab === 'citations' && (
          <>
            {sortedEvidences.length === 0 ? (
              <div className="text-center py-14 text-xs text-slate-400">
                暂无引用证据。检索节点执行后，每条高德 POI、路径、天气与攻略库重排结果将在此编号溯源
              </div>
            ) : (
              <div className="space-y-2.5">
                {sortedEvidences.map((ev) => {
                  const tag = SOURCE_LABELS[ev.source_type] || {
                    label: ev.source_type,
                    cls: 'bg-slate-100 text-slate-700',
                  };
                  const isHighlighted = highlightedCitation === ev.citation_index;
                  return (
                    <div
                      id={`evidence-card-${ev.citation_index}`}
                      key={ev.evidence_id}
                      className={`p-3 rounded-xl border transition ${
                        isHighlighted
                          ? 'bg-teal-50 border-teal-500 ring-2 ring-teal-200'
                          : 'bg-slate-50/70 border-slate-200'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-1">
                        <div className="flex items-center gap-1.5">
                          <span className="inline-flex items-center justify-center px-1.5 py-0.5 text-[11px] font-bold bg-teal-600 text-white rounded">
                            [{ev.citation_index}]
                          </span>
                          <span className="font-mono text-[11px] text-slate-500">
                            {ev.evidence_id}
                          </span>
                          <span className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${tag.cls}`}>
                            {tag.label}
                          </span>
                        </div>
                        {ev.cached && (
                          <span className="text-[10px] bg-sky-100 text-sky-700 px-1.5 py-0.5 rounded">
                            Redis命中
                          </span>
                        )}
                      </div>
                      <div className="text-xs font-semibold text-slate-800">{ev.title}</div>
                      <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">
                        {ev.snippet}
                      </p>
                      <div className="flex items-center justify-between mt-1.5 text-[10px] text-slate-400">
                        <span>{ev.source_name}</span>
                        {ev.source_type === 'rag_kb' && (
                          <span>Rerank 得分: {ev.score.toFixed(3)}</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        )}

        {activeTab === 'checkpoints' && (
          <div className="space-y-4">
            {/* Trace & Token Cost Telemetry */}
            <div className="bg-slate-50 rounded-xl p-3.5 border border-slate-200">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800 mb-2">
                <Database className="w-3.5 h-3.5 text-teal-600" />
                节点耗时与 Token 成本追踪 (Langfuse Trace)
              </div>
              {traces.length === 0 ? (
                <div className="text-xs text-slate-400 py-2">尚无节点执行记录</div>
              ) : (
                <div className="space-y-2">
                  {traces.map((t, i) => (
                    <div
                      key={i}
                      className="bg-white p-2.5 rounded-lg border border-slate-200 text-xs"
                    >
                      <div className="flex items-center justify-between font-semibold text-slate-800">
                        <span>{t.node}</span>
                        <span className="font-mono text-teal-700">{Math.round(t.latency_ms)} ms</span>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">{t.detail}</div>
                      {(t.prompt_tokens > 0 || t.completion_tokens > 0) && (
                        <div className="text-[10px] text-slate-400 mt-1 font-mono">
                          Tokens: {t.prompt_tokens} in / {t.completion_tokens} out · ${t.cost_usd}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* LangGraph Checkpoints Replay */}
            <div>
              <div className="text-xs font-semibold text-slate-800 mb-2">
                Checkpointer 持久化状态快照 ({checkpoints.length})
              </div>
              {checkpoints.length === 0 ? (
                <div className="text-xs text-slate-400">暂无历史断点快照</div>
              ) : (
                <div className="space-y-2">
                  {checkpoints.map((cp) => (
                    <div
                      key={cp.checkpoint_id}
                      className="p-3 bg-slate-50 rounded-xl border border-slate-200 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-slate-800">
                          Step #{cp.step} · {cp.current_node || 'init'}
                        </span>
                        <button
                          type="button"
                          disabled={isStreaming}
                          onClick={() => onReplayCheckpoint(cp.checkpoint_id)}
                          className="inline-flex items-center gap-1 text-[11px] text-teal-700 hover:text-teal-900 font-medium disabled:opacity-40"
                          title="从该历史断点恢复重跑"
                        >
                          <Play className="w-3 h-3" />
                          断点回放
                        </button>
                      </div>
                      <div className="font-mono text-[10px] text-slate-400 truncate mt-0.5">
                        ID: {cp.checkpoint_id}
                      </div>
                      {cp.next_nodes.length > 0 && (
                        <div className="text-[11px] text-slate-600 mt-1">
                          下一跳节点: <code className="text-teal-700">{cp.next_nodes.join(', ')}</code>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
