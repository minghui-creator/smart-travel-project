import React from 'react';
import { CheckCircle2, CircleDot, Loader2, PauseCircle, RotateCcw } from 'lucide-react';
import { NodeTraceSpan } from '../types/travel';

const NODES = [
  { id: 'clarify', title: '1. 需求澄清', sub: 'Clarify & HITL #1' },
  { id: 'plan', title: '2. 大纲规划', sub: 'Plan & HITL #2' },
  { id: 'parallel_retrieve', title: '3. 并行检索', sub: 'FastMCP + RAG' },
  { id: 'cross_validate', title: '4. 交叉校验', sub: 'Code Validators' },
  { id: 'generate_report', title: '5. 报告生成', sub: 'SSE Cited Stream' },
];

interface Props {
  activeNode: string | null;
  isStreaming: boolean;
  interruptNode: string | null;
  traces: NodeTraceSpan[];
}

export const NodePipelineBar: React.FC<Props> = ({
  activeNode,
  isStreaming,
  interruptNode,
  traces,
}) => {
  const traceMap = new Map<string, NodeTraceSpan>();
  traces.forEach((t) => traceMap.set(t.node, t));

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-3.5 shadow-sm">
      <div className="flex items-center justify-between mb-2.5">
        <span className="text-xs font-semibold text-slate-600 uppercase tracking-wider">
          LangGraph StateGraph 五节点编排流水线
        </span>
        {traces.length > 0 && (
          <span className="text-xs text-slate-500">
            累计节点耗时:{' '}
            <strong className="text-slate-700">
              {Math.round(traces.reduce((acc, s) => acc + s.latency_ms, 0))} ms
            </strong>
          </span>
        )}
      </div>

      <div className="grid grid-cols-5 gap-2.5">
        {NODES.map((node) => {
          const span = traceMap.get(node.id);
          const isRunning = isStreaming && activeNode === node.id;
          const isInterrupted = !isStreaming && interruptNode === node.id;
          const isDone = Boolean(span) && !isRunning && !isInterrupted;
          const isRetry = span?.status === 'retry';

          return (
            <div
              key={node.id}
              className={`rounded-lg px-3 py-2 border transition-all ${
                isRunning
                  ? 'bg-teal-50 border-teal-400 ring-2 ring-teal-100'
                  : isInterrupted
                  ? 'bg-amber-50 border-amber-400 ring-2 ring-amber-100'
                  : isDone
                  ? 'bg-emerald-50/50 border-emerald-200'
                  : 'bg-slate-50 border-slate-200 opacity-75'
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="text-xs font-semibold text-slate-800 whitespace-nowrap">
                  {node.title}
                </span>
                {isRunning ? (
                  <Loader2 className="w-3.5 h-3.5 text-teal-600 animate-spin shrink-0" />
                ) : isInterrupted ? (
                  <PauseCircle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
                ) : isRetry ? (
                  <RotateCcw className="w-3.5 h-3.5 text-indigo-600 shrink-0" />
                ) : isDone ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                ) : (
                  <CircleDot className="w-3.5 h-3.5 text-slate-300 shrink-0" />
                )}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5 truncate">{node.sub}</div>
              <div className="mt-1.5 flex items-center justify-between text-[10px]">
                {isInterrupted ? (
                  <span className="text-amber-700 font-medium">等待人工确认</span>
                ) : span ? (
                  <>
                    <span className="font-mono text-slate-600">{Math.round(span.latency_ms)}ms</span>
                    {span.cache_hits > 0 && (
                      <span className="bg-sky-100 text-sky-700 px-1.5 rounded">
                        缓存×{span.cache_hits}
                      </span>
                    )}
                  </>
                ) : (
                  <span className="text-slate-400">待执行</span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
