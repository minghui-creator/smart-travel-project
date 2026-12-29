import React, { useEffect, useRef, useState } from 'react';
import {
  Compass,
  FlaskConical,
  Loader2,
  MapPin,
  Play,
  PlusCircle,
  Send,
  Settings,
  Sparkles,
  Trash2,
  Zap,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  attachActiveTripStream,
  clearAllTripSessions,
  continueStrandedTripStream,
  deleteTripSession,
  fetchCheckpoints,
  fetchHealth,
  fetchSessions,
  fetchTripDetail,
  replayCheckpointStream,
  resumeTripStream,
  sendChatFollowUpStream,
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
  ChatTurnMessage,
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

const ACTIVE_THREAD_STORAGE_KEY = 'smart_travel_active_thread_id';

export const App: React.FC = () => {
  const [view, setView] = useState<'studio' | 'lab'>('studio');
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [showSettings, setShowSettings] = useState(false);

  const [sessions, setSessions] = useState<TripSessionSummary[]>([]);
  const [newQueryInput, setNewQueryInput] = useState('');
  const [followUpInput, setFollowUpInput] = useState('');
  const [autoApprove, setAutoApprove] = useState(false);

  const [threadId, setThreadId] = useState<string | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatTurnMessage[]>([]);
  const [streamingReportMd, setStreamingReportMd] = useState('');
  const [streamingQaMd, setStreamingQaMd] = useState('');

  const [isStreaming, setIsStreaming] = useState(false);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [pendingInterrupt, setPendingInterrupt] = useState<InterruptPayload | null>(null);
  const [strandedNextNodes, setStrandedNextNodes] = useState<string[]>([]);

  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [evidences, setEvidences] = useState<EvidenceItem[]>([]);
  const [traces, setTraces] = useState<NodeTraceSpan[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);

  const [inspectorTab, setInspectorTab] = useState<'validation' | 'citations' | 'checkpoints'>(
    'validation',
  );
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const scrollBottomRef = useRef<HTMLDivElement | null>(null);

  const hasActiveConversation =
    threadId !== null || chatMessages.length > 0 || isStreaming;

  const scrollToLatest = () => {
    setTimeout(() => {
      scrollBottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }, 60);
  };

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
    const savedTid = sessionStorage.getItem(ACTIVE_THREAD_STORAGE_KEY);
    if (savedTid) {
      handleSelectSession(savedTid);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const resetCanvasToNewChat = () => {
    sessionStorage.removeItem(ACTIVE_THREAD_STORAGE_KEY);
    setThreadId(null);
    setChatMessages([]);
    setStreamingReportMd('');
    setStreamingQaMd('');
    setPendingInterrupt(null);
    setValidation(null);
    setEvidences([]);
    setTraces([]);
    setCheckpoints([]);
    setStrandedNextNodes([]);
    setErrorMsg(null);
  };

  const hydrateFromTripDetail = async (tid: string, autoAttachIfRunning = false) => {
    try {
      const [detail, ckpts] = await Promise.all([fetchTripDetail(tid), fetchCheckpoints(tid)]);
      setCheckpoints(ckpts);
      const st = (detail.state || {}) as Record<string, unknown>;

      // Restore persisted multi-turn chat history (or synthesize from legacy single-turn session)
      const persistedMsgs = Array.isArray(st.chat_messages)
        ? (st.chat_messages as ChatTurnMessage[])
        : [];
      if (persistedMsgs.length > 0) {
        setChatMessages(persistedMsgs);
      } else {
        const legacy: ChatTurnMessage[] = [];
        if (st.raw_query) {
          legacy.push({
            id: 'legacy_user',
            role: 'user',
            kind: 'initial_query',
            content: String(st.raw_query),
            timestamp: '',
          });
        }
        if (st.final_report_markdown) {
          legacy.push({
            id: 'legacy_report',
            role: 'assistant',
            kind: 'itinerary_report',
            content: String(st.final_report_markdown),
            timestamp: '',
          });
        }
        setChatMessages(legacy);
      }

      setStreamingReportMd('');
      setStreamingQaMd('');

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
      const intr = (detail.pending_interrupt as InterruptPayload) || null;
      setPendingInterrupt(intr);
      const nextNodes = Array.isArray(detail.next_nodes) ? (detail.next_nodes as string[]) : [];
      const isLiveRunning = Boolean(detail.active_stream);

      if (isLiveRunning && autoAttachIfRunning) {
        setStrandedNextNodes([]);
        setIsStreaming(true);
        try {
          await attachActiveTripStream(tid, { onEvent: handleSSEEvent });
        } finally {
          setIsStreaming(false);
          setActiveNode(null);
        }
      } else if (!isLiveRunning && !intr && nextNodes.length > 0 && detail.status !== 'completed') {
        setStrandedNextNodes(nextNodes);
      } else {
        setStrandedNextNodes([]);
      }
    } catch {
      sessionStorage.removeItem(ACTIVE_THREAD_STORAGE_KEY);
    }
  };

  const handleSSEEvent = (eventName: string, data: Record<string, unknown>) => {
    if (eventName === 'session.created' || eventName === 'session.idempotent_hit') {
      if (data.thread_id) {
        const tid = String(data.thread_id);
        setThreadId(tid);
        sessionStorage.setItem(ACTIVE_THREAD_STORAGE_KEY, tid);
        refreshSidebarAndHealth();
      }
    } else if (eventName === 'node.start') {
      setActiveNode(String(data.node));
      if (data.node === 'generate_report') {
        setStreamingReportMd('');
      }
    } else if (eventName === 'node.complete') {
      if (data.span) {
        const spanObj = data.span as NodeTraceSpan;
        setTraces((prev) => {
          const exists = prev.some(
            (p) => p.node === spanObj.node && p.timestamp === spanObj.timestamp,
          );
          return exists ? prev : [...prev, spanObj];
        });
      }
    } else if (eventName === 'validation.report') {
      if (data.report) {
        setValidation(data.report as ValidationReport);
      }
    } else if (eventName === 'report.delta') {
      setStreamingReportMd((prev) => prev + String(data.delta || ''));
    } else if (eventName === 'chat.start') {
      setStreamingQaMd('');
    } else if (eventName === 'chat.delta') {
      setStreamingQaMd((prev) => prev + String(data.delta || ''));
    } else if (eventName === 'hitl.interrupt') {
      setPendingInterrupt((data.interrupt as InterruptPayload) || null);
      scrollToLatest();
    } else if (eventName === 'error') {
      setErrorMsg(String(data.message || '执行异常'));
    } else if (eventName === 'done') {
      const tid = String(data.thread_id || threadId || '');
      if (tid) {
        hydrateFromTripDetail(tid, false);
      }
      refreshSidebarAndHealth();
    }
  };

  const handleStartNewTrip = async (promptOverride?: string) => {
    const q = (promptOverride ?? newQueryInput).trim();
    if (!q || isStreaming) return;

    setErrorMsg(null);
    setNewQueryInput('');
    setThreadId(null);
    setPendingInterrupt(null);
    setStreamingReportMd('');
    setStreamingQaMd('');
    setValidation(null);
    setEvidences([]);
    setTraces([]);
    setCheckpoints([]);
    setStrandedNextNodes([]);
    setChatMessages([
      {
        id: `local_${Date.now()}`,
        role: 'user',
        kind: 'initial_query',
        content: q,
        timestamp: new Date().toISOString(),
      },
    ]);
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

  const handleSendFollowUp = async () => {
    const msg = followUpInput.trim();
    if (!msg || !threadId || isStreaming) return;

    setFollowUpInput('');
    setErrorMsg(null);
    setStreamingReportMd('');
    setStreamingQaMd('');
    setChatMessages((prev) => [
      ...prev,
      {
        id: `local_${Date.now()}`,
        role: 'user',
        kind: 'followup',
        content: msg,
        timestamp: new Date().toISOString(),
      },
    ]);
    scrollToLatest();
    setIsStreaming(true);

    try {
      await sendChatFollowUpStream(threadId, msg, { onEvent: handleSSEEvent });
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
      scrollToLatest();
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
    sessionStorage.setItem(ACTIVE_THREAD_STORAGE_KEY, tid);
    setErrorMsg(null);
    setStreamingReportMd('');
    setStreamingQaMd('');
    setValidation(null);
    setEvidences([]);
    setTraces([]);
    setStrandedNextNodes([]);
    await hydrateFromTripDetail(tid, true);
  };

  const handleContinueStranded = async () => {
    if (!threadId || isStreaming) return;
    setErrorMsg(null);
    setStrandedNextNodes([]);
    setIsStreaming(true);
    try {
      await continueStrandedTripStream(threadId, { onEvent: handleSSEEvent });
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
    }
  };

  const handleDeleteSession = async (e: React.MouseEvent, tid: string) => {
    e.stopPropagation();
    await deleteTripSession(tid);
    if (threadId === tid) {
      resetCanvasToNewChat();
    }
    await refreshSidebarAndHealth();
  };

  const handleClearAllSessions = async () => {
    if (sessions.length === 0) return;
    if (!window.confirm('确定清空全部历史出行记录吗？')) return;
    await clearAllTripSessions();
    resetCanvasToNewChat();
    await refreshSidebarAndHealth();
  };

  const handleCitationClick = (num: number) => {
    setInspectorTab('citations');
    setHighlightedCitation(num);
  };

  return (
    <div className="h-screen flex flex-col bg-slate-50 overflow-hidden">
      <header className="h-14 bg-white border-b border-slate-200 px-5 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-teal-600 flex items-center justify-center text-white shadow-sm">
            <Compass className="w-4 h-4" />
          </div>
          <h1 className="text-sm font-bold text-slate-900 tracking-tight">
            智能出行规划 Agent 平台
          </h1>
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
              行程规划
            </button>
            <button
              type="button"
              onClick={() => setView('lab')}
              className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-md text-xs font-semibold transition ${
                view === 'lab' ? 'bg-white text-purple-700 shadow-sm' : 'text-slate-600'
              }`}
            >
              <FlaskConical className="w-3.5 h-3.5" />
              检索与工具调试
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
                模型: {health.components.llm.configured ? '在线' : '离线'}
              </span>
              <span
                className={`px-2 py-0.5 rounded-full font-medium ${
                  health.components.amap_mcp.configured
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-sky-100 text-sky-800'
                }`}
              >
                地图: {health.components.amap_mcp.configured ? '实况' : '离线'}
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
          {/* Left Sidebar: Clean 2-line session cards */}
          <aside className="w-64 bg-white border-r border-slate-200 flex flex-col shrink-0">
            <div className="p-3 border-b border-slate-100">
              <button
                type="button"
                disabled={isStreaming}
                onClick={resetCanvasToNewChat}
                className="w-full inline-flex items-center justify-center gap-1.5 bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-xs font-semibold py-2.5 rounded-lg transition"
              >
                <PlusCircle className="w-3.5 h-3.5" />
                新建出行规划
              </button>
            </div>

            <div className="px-3 py-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold text-slate-400">
                历史行程 ({sessions.length})
              </span>
              {sessions.length > 0 && (
                <button
                  type="button"
                  onClick={handleClearAllSessions}
                  className="text-[11px] text-slate-400 hover:text-rose-600 transition"
                >
                  清空
                </button>
              )}
            </div>

            <div className="flex-1 overflow-y-auto px-2 space-y-1 pb-4">
              {sessions.map((s) => {
                const badge =
                  s.status === 'completed'
                    ? { text: '已完成', cls: 'bg-emerald-100 text-emerald-800' }
                    : s.status === 'running'
                      ? { text: '执行中', cls: 'bg-sky-100 text-sky-800 animate-pulse' }
                      : s.status === 'interrupted_mid_run'
                        ? { text: '可续跑', cls: 'bg-amber-100 text-amber-800' }
                        : { text: '待确认', cls: 'bg-amber-100 text-amber-800' };
                return (
                  <div
                    key={s.thread_id}
                    role="button"
                    tabIndex={0}
                    onClick={() => handleSelectSession(s.thread_id)}
                    onKeyDown={(e) => e.key === 'Enter' && handleSelectSession(s.thread_id)}
                    className={`group relative w-full text-left px-2.5 py-2 rounded-xl border transition cursor-pointer ${
                      threadId === s.thread_id
                        ? 'bg-teal-50/80 border-teal-300'
                        : 'bg-white border-transparent hover:bg-slate-50 hover:border-slate-200'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-xs font-semibold text-slate-800 truncate">
                        {s.title}
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <span className={`text-[10px] px-1.5 py-0.5 rounded ${badge.cls}`}>
                          {badge.text}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => handleDeleteSession(e, s.thread_id)}
                          className="opacity-0 group-hover:opacity-100 p-0.5 rounded hover:bg-rose-100 text-slate-400 hover:text-rose-600 transition"
                          title="删除"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 mt-1 text-[11px] text-slate-400">
                      <span className="inline-flex items-center gap-0.5 truncate">
                        <MapPin className="w-3 h-3 shrink-0" />
                        {s.destination} · {s.days}天
                      </span>
                      {s.budget_cny && <span>¥{Math.round(s.budget_cny)}</span>}
                    </div>
                  </div>
                );
              })}
            </div>
          </aside>

          {/* Center Main Area: Centered New-Chat Hero OR Continuous Thread + Bottom Input */}
          <main className="flex-1 flex flex-col overflow-hidden">
            {!hasActiveConversation ? (
              <div className="flex-1 flex flex-col items-center justify-center p-6">
                <div className="max-w-2xl w-full space-y-5">
                  <div className="text-center space-y-1.5">
                    <h2 className="text-xl font-bold text-slate-900">想去哪里走走？</h2>
                    <p className="text-xs text-slate-500">
                      告诉我目的地、出发城市、天数或预算，生成后可继续追问或随时调整行程
                    </p>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={newQueryInput}
                        onChange={(e) => setNewQueryInput(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleStartNewTrip()}
                        placeholder="例如：周末周一周二去青岛玩，目前在山西太谷，预算3000，想吃海鲜爬崂山"
                        className="flex-1 text-sm px-3.5 py-2.5 rounded-xl border border-slate-200 focus:outline-none focus:border-teal-500"
                        autoFocus
                      />
                      <button
                        type="button"
                        disabled={!newQueryInput.trim() || isStreaming}
                        onClick={() => handleStartNewTrip()}
                        className="inline-flex items-center gap-1.5 bg-teal-600 hover:bg-teal-700 disabled:opacity-50 text-white text-xs font-semibold px-5 py-2.5 rounded-xl shadow-sm transition"
                      >
                        <Send className="w-3.5 h-3.5" />
                        开始规划
                      </button>
                    </div>

                    <div className="mt-3 flex items-center justify-between gap-2">
                      <span className="text-[11px] text-slate-400 flex items-center gap-1">
                        <Sparkles className="w-3 h-3 text-teal-600" />
                        试试这些例子：
                      </span>
                      <label className="inline-flex items-center gap-1.5 text-xs text-slate-500 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={autoApprove}
                          onChange={(e) => setAutoApprove(e.target.checked)}
                          className="rounded text-teal-600 focus:ring-teal-500"
                        />
                        <Zap className="w-3.5 h-3.5 text-amber-500" />
                        跳过确认直出方案
                      </label>
                    </div>

                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {PRESET_PROMPTS.map((p) => (
                        <button
                          key={p}
                          type="button"
                          onClick={() => handleStartNewTrip(p)}
                          className="text-xs bg-slate-50 hover:bg-teal-50 hover:text-teal-700 border border-slate-200/80 text-slate-600 px-3 py-1.5 rounded-xl transition text-left"
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <>
                {/* Scrollable Conversation Timeline */}
                <div className="flex-1 overflow-y-auto px-6 py-5">
                  <div className="max-w-4xl mx-auto space-y-5">
                    {chatMessages.map((msg, idx) => {
                      if (msg.role === 'user') {
                        return (
                          <div key={msg.id || idx} className="flex justify-end">
                            <div className="max-w-2xl bg-teal-600 text-white text-sm px-4 py-2.5 rounded-2xl rounded-tr-sm shadow-sm">
                              {msg.content}
                            </div>
                          </div>
                        );
                      }

                      if (msg.kind === 'itinerary_report' || msg.kind === 'itinerary_update') {
                        return (
                          <div key={msg.id || idx} className="space-y-2">
                            {idx === 1 && traces.length > 0 && !isStreaming && (
                              <NodePipelineBar
                                activeNode={null}
                                isStreaming={false}
                                interruptNode={null}
                                traces={traces}
                              />
                            )}
                            {msg.kind === 'itinerary_update' && (
                              <div className="text-xs text-teal-700 font-semibold px-1">
                                已根据你的追问要求更新行程方案：
                              </div>
                            )}
                            <CitedMarkdownReport
                              markdown={msg.content}
                              onSelectCitation={handleCitationClick}
                              onOpenCitationsTab={() => setInspectorTab('citations')}
                            />
                          </div>
                        );
                      }

                      return (
                        <div key={msg.id || idx} className="flex justify-start">
                          <div className="max-w-3xl w-full bg-white border border-slate-200 rounded-2xl rounded-tl-sm px-5 py-4 shadow-sm markdown-body text-sm">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                          </div>
                        </div>
                      );
                    })}

                    {/* Active pipeline progress when executing or paused */}
                    {(isStreaming || pendingInterrupt || strandedNextNodes.length > 0) &&
                      !streamingQaMd && (
                        <NodePipelineBar
                          activeNode={activeNode}
                          isStreaming={isStreaming}
                          interruptNode={pendingInterrupt?.node || null}
                          traces={traces}
                        />
                      )}

                    {errorMsg && (
                      <div className="bg-rose-50 border border-rose-200 text-rose-800 text-xs p-3.5 rounded-xl">
                        提示：{errorMsg}
                      </div>
                    )}

                    {strandedNextNodes.length > 0 && !pendingInterrupt && !isStreaming && (
                      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex items-center justify-between gap-3">
                        <div className="text-xs text-amber-900">
                          <div className="font-semibold">任务在页面断开时已保存进度断点</div>
                          <div className="text-amber-700 mt-0.5">
                            点击右侧按钮即可从断点处继续生成行程。
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={handleContinueStranded}
                          className="inline-flex items-center gap-1.5 bg-amber-600 hover:bg-amber-700 text-white text-xs font-semibold px-4 py-2 rounded-lg shrink-0 transition"
                        >
                          <Play className="w-3.5 h-3.5" />
                          继续生成
                        </button>
                      </div>
                    )}

                    {pendingInterrupt?.interrupt_type === 'clarification' && (
                      <HitlClarifyCard
                        interrupt={pendingInterrupt}
                        onSubmit={handleResumeClarification}
                        disabled={isStreaming}
                      />
                    )}

                    {pendingInterrupt?.interrupt_type === 'outline_review' &&
                      pendingInterrupt.outline && (
                        <HitlOutlineEditor
                          outline={pendingInterrupt.outline}
                          message={pendingInterrupt.message}
                          onApprove={handleApproveOutline}
                          disabled={isStreaming}
                        />
                      )}

                    {/* Live streaming itinerary report */}
                    {isStreaming && streamingReportMd && (
                      <CitedMarkdownReport
                        markdown={streamingReportMd}
                        onSelectCitation={handleCitationClick}
                        onOpenCitationsTab={() => setInspectorTab('citations')}
                      />
                    )}

                    {/* Live streaming conversational Q&A */}
                    {isStreaming && streamingQaMd && (
                      <div className="flex justify-start">
                        <div className="max-w-3xl w-full bg-white border border-slate-200 rounded-2xl rounded-tl-sm px-5 py-4 shadow-sm markdown-body text-sm">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>{streamingQaMd}</ReactMarkdown>
                        </div>
                      </div>
                    )}

                    {isStreaming && !streamingReportMd && !streamingQaMd && !activeNode && (
                      <div className="flex items-center gap-2 text-xs text-slate-500 px-1">
                        <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-600" />
                        正在思考并检索当地信息...
                      </div>
                    )}

                    <div ref={scrollBottomRef} />
                  </div>
                </div>

                {/* Bottom-Docked Continuous Chat Bar */}
                <div className="bg-white border-t border-slate-200 px-6 py-3.5 shrink-0">
                  <div className="max-w-4xl mx-auto flex items-center gap-2.5">
                    <input
                      type="text"
                      value={followUpInput}
                      disabled={isStreaming || Boolean(pendingInterrupt)}
                      onChange={(e) => setFollowUpInput(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && handleSendFollowUp()}
                      placeholder={
                        pendingInterrupt
                          ? '请先在上方卡片确认信息或大纲后继续...'
                          : isStreaming
                            ? '正在生成回复...'
                            : '继续追问（如：还有其他推荐地点吗？吃海鲜去哪？），或直接说想怎么修改行程...'
                      }
                      className="flex-1 text-sm px-4 py-2.5 rounded-xl border border-slate-200 bg-slate-50/60 focus:bg-white focus:outline-none focus:border-teal-500 disabled:opacity-60"
                    />
                    <button
                      type="button"
                      disabled={
                        !followUpInput.trim() || isStreaming || Boolean(pendingInterrupt) || !threadId
                      }
                      onClick={handleSendFollowUp}
                      className="inline-flex items-center gap-1.5 bg-teal-600 hover:bg-teal-700 disabled:opacity-40 text-white text-xs font-semibold px-4 py-2.5 rounded-xl shadow-sm transition shrink-0"
                    >
                      <Send className="w-3.5 h-3.5" />
                      发送
                    </button>
                  </div>
                </div>
              </>
            )}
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
