import React from 'react';
import { CheckCircle2, CircleDot, Loader2, PauseCircle, RotateCcw } from 'lucide-react';
import { NodeTraceSpan } from '../types/travel';

const NODES = [
  { id: 'clarify', title: '1. 需求确认' },
  { id: 'plan', title: '2. 行程大纲' },
  { id: 'parallel_retrieve', title: '3. 实况检索' },
  { id: 'cross_validate', title: '4. 合理性核验' },
  { id: 'generate_report', title: '5. 生成方案' },
];

interface Props {
  activeNode: string | null;
  isStreaming: boolean;
  interruptNode: string | null;
  traces: NodeTraceSpan[];
}

function formatDuration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export const NodePipelineBar: React.FC<Props> = ({
  activeNode,
  isStreaming,
  interruptNode,
  traces,
}) => {
  const traceMap = new Map<string, NodeTraceSpan>();
  traces.forEach((t) => traceMap.set(t.node, t));
  const totalMs = traces.reduce((acc, s) => acc + s.latency_ms, 0);

  return (
    <div className="bg-white border border-slate-200 rounded-xl px-3.5 py-3 shadow-sm">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold text-slate-700">规划进度</span>
        {traces.length > 0 && (
          <span className="text-xs text-slate-500">
            耗时 <strong className="text-slate-700 font-mono">{formatDuration(totalMs)}</strong>
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5 gap-2">
        {NODES.map((node) => {
          const span = traceMap.get(node.id);
          const isRunning = isStreaming && activeNode === node.id;
          const isInterrupted = !isStreaming && interruptNode === node.id;
          const isDone = Boolean(span) && !isRunning && !isInterrupted;
          const isRetry = span?.status === 'retry';

          return (
            <div
              key={node.id}
              className={`min-w-0 rounded-lg px-2.5 py-2 border transition-all ${
                isRunning
                  ? 'bg-teal-50 border-teal-400 ring-2 ring-teal-100'
                  : isInterrupted
                    ? 'bg-amber-50 border-amber-400 ring-2 ring-amber-100'
                    : isDone
                      ? 'bg-emerald-50/50 border-emerald-200'
                      : 'bg-slate-50 border-slate-200 opacity-75'
              }`}
            >
              <div className="flex items-center justify-between gap-1 min-w-0">
                <span className="text-xs font-semibold text-slate-800 truncate" title={node.title}>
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
              <div className="mt-1 text-[11px]">
                {isRunning ? (
                  <span className="text-teal-700 font-medium">处理中...</span>
                ) : isInterrupted ? (
                  <span className="text-amber-700 font-medium">待确认</span>
                ) : span ? (
                  <span className="font-mono text-slate-500">{formatDuration(span.latency_ms)}</span>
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
