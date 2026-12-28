import React, { useEffect, useState } from 'react';
import {
  Compass,
  FlaskConical,
  MapPin,
  PlusCircle,
  Send,
  Settings,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  fetchCheckpoints,
  fetchHealth,
  fetchSessions,
  fetchTripDetail,
  replayCheckpointStream,
  resumeTripStream,
  startTripStream,
} from './api/client';
import { CitedMarkdownReport } from './components/CitedMarkdownReport';
import { HitlClarifyCard } from './components/HitlClarifyCard';
import { HitlOutlineEditor } from './components/HitlOutlineEditor';
import { InspectorDrawer } from './components/InspectorDrawer';
import { NodePipelineBar } from './components/NodePipelineBar';
import { RagMcpLab } from './components/RagMcpLab';
import { SettingsModal } from './components/SettingsModal';
import {
  CheckpointItem,
  EvidenceItem,
  InterruptPayload,
  NodeTraceSpan,
  SystemHealth,
  TripOutline,
  TripSessionSummary,
  ValidationReport,
} from './types/travel';

const PRESET_PROMPTS = [
  '周末杭州两天、别太赶、预算 1000',
  '周日和周一南京两天想去南京博物院和玄武湖，预算 850',
  '从上海坐高铁去苏州玩两天，园林慢游别太赶，预算 750',
  '成都周末两天巴适慢生活，看大熊猫喝盖碗茶吃火锅，预算 900',
];

export const App: React.FC = () => {
  const [view, setView] = useState<'studio' | 'lab'>('studio');
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [showSettings, setShowSettings] = useState(false);

  const [sessions, setSessions] = useState<TripSessionSummary[]>([]);
  const [queryInput, setQueryInput] = useState(PRESET_PROMPTS[0]);
  const [autoApprove, setAutoApprove] = useState(false);

  const [threadId, setThreadId] = useState<string | null>(null);
  const [currentQuery, setCurrentQuery] = useState<string>('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [pendingInterrupt, setPendingInterrupt] = useState<InterruptPayload | null>(null);

  const [reportMarkdown, setReportMarkdown] = useState('');
  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [evidences, setEvidences] = useState<EvidenceItem[]>([]);
  const [traces, setTraces] = useState<NodeTraceSpan[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);

  const [inspectorTab, setInspectorTab] = useState<'validation' | 'citations' | 'checkpoints'>(
    'validation',
  );
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshSidebarAndHealth = async () => {
    try {
      const [h, list] = await Promise.all([fetchHealth(), fetchSessions()]);
      setHealth(h);
      setSessions(list);
    } catch {
      // Backend still starting up
    }
  };

  useEffect(() => {
    refreshSidebarAndHealth();
  }, []);

  const hydrateFromTripDetail = async (tid: string) => {
    const [detail, ckpts] = await Promise.all([fetchTripDetail(tid), fetchCheckpoints(tid)]);
    setCheckpoints(ckpts);
    const st = (detail.state || {}) as Record<string, unknown>;
    setCurrentQuery(String(st.raw_query || ''));
    if (st.final_report_markdown) {
      setReportMarkdown(String(st.final_report_markdown));
    }
    if (st.validation_report) {
      setValidation(st.validation_report as ValidationReport);
    }
    if (st.evidences) {
      const evMap = st.evidences as Record<string, EvidenceItem>;
      setEvidences(Object.values(evMap));
    }
    if (st.node_traces) {
      setTraces(st.node_traces as NodeTraceSpan[]);
    }
    setPendingInterrupt((detail.pending_interrupt as InterruptPayload) || null);
  };

  const handleSSEEvent = (eventName: string, data: Record<string, unknown>) => {
    if (eventName === 'session.created' || eventName === 'session.idempotent_hit') {
      if (data.thread_id) setThreadId(String(data.thread_id));
    } else if (eventName === 'node.start') {
      setActiveNode(String(data.node));
      if (data.node === 'generate_report') {
        setReportMarkdown('');
      }
    } else if (eventName === 'node.complete') {
      if (data.span) {
        setTraces((prev) => [...prev, data.span as NodeTraceSpan]);
      }
    } else if (eventName === 'validation.report') {
      if (data.report) {
        setValidation(data.report as ValidationReport);
      }
    } else if (eventName === 'report.delta') {
      setReportMarkdown((prev) => prev + String(data.delta || ''));
    } else if (eventName === 'hitl.interrupt') {
      setPendingInterrupt((data.interrupt as InterruptPayload) || null);
    } else if (eventName === 'error') {
      setErrorMsg(String(data.message || '执行异常'));
    } else if (eventName === 'done') {
      const tid = String(data.thread_id || threadId || '');
      if (tid) {
        hydrateFromTripDetail(tid);
      }
      refreshSidebarAndHealth();
    }
  };

  const handleStartNewTrip = async (promptOverride?: string) => {
    const q = (promptOverride ?? queryInput).trim();
    if (!q || isStreaming) return;

    setErrorMsg(null);
    setCurrentQuery(q);
    setThreadId(null);
    setPendingInterrupt(null);
    setReportMarkdown('');
    setValidation(null);
    setEvidences([]);
    setTraces([]);
    setCheckpoints([]);
    setIsStreaming(true);

    try {
      await startTripStream(q, autoApprove, {
        onEvent: handleSSEEvent,
      });
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
    }
  };

  const handleResumeClarification = async (payload: Record<string, unknown>) => {
    if (!threadId || isStreaming) return;
    setErrorMsg(null);
    setPendingInterrupt(null);
    setIsStreaming(true);
    try {
      await resumeTripStream(threadId, payload, { onEvent: handleSSEEvent });
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
    }
  };

  const handleApproveOutline = async (updatedOutline: TripOutline) => {
    if (!threadId || isStreaming) return;
    setErrorMsg(null);
    setPendingInterrupt(null);
    setIsStreaming(true);
    try {
      await resumeTripStream(
        threadId,
        { action: 'approve', outline: updatedOutline },
        { onEvent: handleSSEEvent },
      );
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
    }
  };

  const handleReplayCheckpoint = async (checkpointId: string) => {
    if (!threadId || isStreaming) return;
    setErrorMsg(null);
    setPendingInterrupt(null);
    setIsStreaming(true);
    try {
      await replayCheckpointStream(threadId, checkpointId, undefined, {
        onEvent: handleSSEEvent,
      });
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
    }
  };

  const handleSelectSession = async (tid: string) => {
    if (isStreaming) return;
    setView('studio');
    setThreadId(tid);
    setErrorMsg(null);
    setReportMarkdown('');
    setValidation(null);
    setEvidences([]);
    setTraces([]);
    await hydrateFromTripDetail(tid);
  };

  const handleCitationClick = (num: number) => {
    setInspectorTab('citations');
    setHighlightedCitation(num);
  };

  return (
    <div className="h-screen flex flex-col bg-slate-50 overflow-hidden">
      <header className="h-14 bg-white border-b border-slate-200 px-5 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-teal-600 flex items-center justify-center text-white shadow-sm">
            <Compass className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-sm font-bold text-slate-900 leading-tight">
              智能出行规划 Agent 平台
            </h1>
            <p className="text-[11px] text-slate-500">
              LangGraph 五节点编排 · FastMCP 工具层 · pgvector + BM25 + bge-reranker-v2-m3 · 代码约束校验
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="bg-slate-100 p-1 rounded-lg flex items-center gap-1 mr-2">
            <button
              type="button"
              onClick={() => setView('studio')}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition ${
                view === 'studio' ? 'bg-white text-teal-700 shadow-sm' : 'text-slate-600'
              }`}
            >
              行程规划工作台
            </button>
            <button
              type="button"
              onClick={() => setView('lab')}
              className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-md text-xs font-semibold transition ${
                view === 'lab' ? 'bg-white text-purple-700 shadow-sm' : 'text-slate-600'
              }`}
            >
              <FlaskConical className="w-3.5 h-3.5" />
              RAG & MCP 实验室
            </button>
          </div>

          {health && (
            <div className="hidden md:flex items-center gap-1.5 text-[11px] mr-2">
              <span
                className={`px-2 py-0.5 rounded-full font-medium ${
                  health.components.llm.configured
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-slate-200 text-slate-700'
                }`}
              >
                LLM: {health.components.llm.configured ? '云端在线' : '规则兜底'}
              </span>
              <span
                className={`px-2 py-0.5 rounded-full font-medium ${
                  health.components.amap_mcp.configured
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-sky-100 text-sky-800'
                }`}
              >
                高德MCP: {health.components.amap_mcp.configured ? '实况API' : '离线数据集'}
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={() => setShowSettings(true)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 px-3 py-1.5 rounded-lg border border-slate-200"
          >
            <Settings className="w-3.5 h-3.5" />
            API 设置
          </button>
        </div>
      </header>

      {view === 'lab' ? (
        <div className="flex-1 overflow-y-auto">
          <RagMcpLab />
        </div>
      ) : (
        <div className="flex-1 flex overflow-hidden">
          <aside className="w-72 bg-white border-r border-slate-200 flex flex-col shrink-0">
            <div className="p-3 border-b border-slate-200">
              <button
                type="button"
                onClick={() => {
                  setThreadId(null);
                  setCurrentQuery('');
                  setReportMarkdown('');
                  setPendingInterrupt(null);
                  setValidation(null);
                  setEvidences([]);
                  setTraces([]);
                  setCheckpoints([]);
                }}
                className="w-full inline-flex items-center justify-center gap-1.5 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold py-2.5 rounded-lg transition"
              >
                <PlusCircle className="w-3.5 h-3.5" />
                新建出行规划任务
              </button>
            </div>

            <div className="px-3 py-2 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              历史任务与断点记录 ({sessions.length})
            </div>

            <div className="flex-1 overflow-y-auto px-2 space-y-1.5 pb-4">
              {sessions.map((s) => (
                <button
                  key={s.thread_id}
                  type="button"
                  onClick={() => handleSelectSession(s.thread_id)}
                  className={`w-full text-left p-2.5 rounded-xl border transition ${
                    threadId === s.thread_id
                      ? 'bg-teal-50 border-teal-300'
                      : 'bg-white border-slate-100 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-xs font-semibold text-slate-800 truncate">
                      {s.title}
                    </span>
                    <span
                      className={`text-[10px] px-1.5 py-0.5 rounded shrink-0 ${
                        s.status === 'completed'
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {s.status === 'completed' ? '已完成' : '待人工确认'}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-500 truncate mt-0.5">{s.raw_query}</p>
                  <div className="flex items-center gap-2 mt-1.5 text-[10px] text-slate-400">
                    <span className="inline-flex items-center gap-0.5">
                      <MapPin className="w-3 h-3" />
                      {s.destination} · {s.days}天
                    </span>
                    {s.budget_cny && <span>¥{s.budget_cny}</span>}
                  </div>
                </button>
              ))}
            </div>
          </aside>

          <main className="flex-1 flex flex-col overflow-hidden">
            <div className="flex-1 overflow-y-auto p-6 space-y-5 max-w-5xl mx-auto w-full">
              <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={queryInput}
                    onChange={(e) => setQueryInput(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleStartNewTrip()}
                    placeholder="输入模糊出行需求，例如：周末杭州两天、别太赶、预算 1000"
                    className="flex-1 text-sm px-3.5 py-2.5 rounded-xl border border-slate-200 focus:outline-none focus:border-teal-500"
                  />
                  <button
                    type="button"
                    disabled={isStreaming}
                    onClick={() => handleStartNewTrip()}
                    className="inline-flex items-center gap-2 bg-teal-600 hover:bg-teal-700 disabled:opacity-50 text-white text-xs font-semibold px-5 py-2.5 rounded-xl shadow-sm transition"
                  >
                    <Send className="w-3.5 h-3.5" />
                    {isStreaming ? '编排执行中...' : '开始智能规划'}
                  </button>
                </div>

                <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] text-slate-400 flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-teal-600" />
                      典型测试样例:
                    </span>
                    {PRESET_PROMPTS.map((p) => (
                      <button
                        key={p}
                        type="button"
                        onClick={() => {
                          setQueryInput(p);
                          handleStartNewTrip(p);
                        }}
                        className="text-[11px] bg-slate-100 hover:bg-teal-50 hover:text-teal-700 text-slate-600 px-2.5 py-1 rounded-full transition"
                      >
                        {p}
                      </button>
                    ))}
                  </div>

                  <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={autoApprove}
                      onChange={(e) => setAutoApprove(e.target.checked)}
                      className="rounded text-teal-600 focus:ring-teal-500"
                    />
                    <Zap className="w-3.5 h-3.5 text-amber-500" />
                    跳过人工确认直出报告
                  </label>
                </div>
              </div>

              {(currentQuery || isStreaming || traces.length > 0) && (
                <NodePipelineBar
                  activeNode={activeNode}
                  isStreaming={isStreaming}
                  interruptNode={pendingInterrupt?.node || null}
                  traces={traces}
                />
              )}

              {errorMsg && (
                <div className="bg-rose-50 border border-rose-200 text-rose-800 text-xs p-3.5 rounded-xl">
                  执行提示：{errorMsg}
                </div>
              )}

              {pendingInterrupt?.interrupt_type === 'clarification' && (
                <HitlClarifyCard
                  interrupt={pendingInterrupt}
                  onSubmit={handleResumeClarification}
                  disabled={isStreaming}
                />
              )}

              {pendingInterrupt?.interrupt_type === 'outline_review' && pendingInterrupt.outline && (
                <HitlOutlineEditor
                  outline={pendingInterrupt.outline}
                  message={pendingInterrupt.message}
                  onApprove={handleApproveOutline}
                  disabled={isStreaming}
                />
              )}

              {reportMarkdown && (
                <CitedMarkdownReport
                  markdown={reportMarkdown}
                  onSelectCitation={handleCitationClick}
                />
              )}
            </div>
          </main>

          <InspectorDrawer
            activeTab={inspectorTab}
            setActiveTab={setInspectorTab}
            validation={validation}
            evidences={evidences}
            highlightedCitation={highlightedCitation}
            traces={traces}
            checkpoints={checkpoints}
            onReplayCheckpoint={handleReplayCheckpoint}
            isStreaming={isStreaming}
          />
        </div>
      )}

      {showSettings && (
        <SettingsModal
          health={health}
          onClose={() => setShowSettings(false)}
          onUpdated={(h) => setHealth(h)}
        />
      )}
    </div>
  );
};

export default App;
