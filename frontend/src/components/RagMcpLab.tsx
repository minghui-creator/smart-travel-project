import React, { useState } from 'react';
import { Compass, Layers, Search, Wrench } from 'lucide-react';
import { invokeMCPTool, searchKnowledgeBase } from '../api/client';

export const RagMcpLab: React.FC = () => {
  const [ragQuery, setRagQuery] = useState('周末杭州两天别太赶，灵隐寺门票和博物馆周一闭馆怎么安排？');
  const [ragCity, setRagCity] = useState('杭州');
  const [ragResult, setRagResult] = useState<Record<string, unknown> | null>(null);
  const [ragLoading, setRagLoading] = useState(false);

  const [toolName, setToolName] = useState('amap_poi_search');
  const [toolCity, setToolCity] = useState('杭州');
  const [toolKw, setToolKw] = useState('西湖 灵隐寺');
  const [toolResult, setToolResult] = useState<Record<string, unknown> | null>(null);
  const [toolLoading, setToolLoading] = useState(false);

  const handleSearchRag = async () => {
    setRagLoading(true);
    try {
      const res = await searchKnowledgeBase(ragQuery, ragCity);
      setRagResult(res);
    } finally {
      setRagLoading(false);
    }
  };

  const handleInvokeTool = async () => {
    setToolLoading(true);
    try {
      const args: Record<string, unknown> = { city: toolCity };
      if (toolName === 'amap_poi_search') {
        args.keywords = toolKw;
      } else if (toolName === 'amap_route_plan') {
        args.origin_name = '断桥残雪';
        args.destination_name = '雷峰塔';
        args.mode = 'transit';
      } else if (toolName === 'intercity_ticket_query') {
        args.origin = '上海';
        args.destination = toolCity;
      }
      const res = await invokeMCPTool(toolName, args);
      setToolResult(res);
    } finally {
      setToolLoading(false);
    }
  };

  const candidates = (ragResult?.results as Array<Record<string, unknown>>) || [];
  const rewrites = (ragResult?.rewritten_queries as string[]) || [];

  return (
    <div className="max-w-6xl mx-auto p-6 grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* Agentic RAG Playground */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
        <div className="flex items-center gap-2 mb-3">
          <Layers className="w-5 h-5 text-purple-600" />
          <h2 className="text-sm font-bold text-slate-900">
            Agentic RAG 检索链路调试台（Query改写 + pgvector/BM25 双路召回 + bge-reranker-v2-m3）
          </h2>
        </div>

        <div className="flex gap-2 mb-3">
          <input
            type="text"
            value={ragCity}
            onChange={(e) => setRagCity(e.target.value)}
            placeholder="城市过滤"
            className="w-24 text-xs px-3 py-2 border border-slate-200 rounded-lg"
          />
          <input
            type="text"
            value={ragQuery}
            onChange={(e) => setRagQuery(e.target.value)}
            placeholder="输入模糊旅游问题..."
            className="flex-1 text-xs px-3 py-2 border border-slate-200 rounded-lg"
          />
          <button
            type="button"
            onClick={handleSearchRag}
            disabled={ragLoading}
            className="inline-flex items-center gap-1.5 bg-purple-600 hover:bg-purple-700 text-white text-xs font-semibold px-4 py-2 rounded-lg"
          >
            <Search className="w-3.5 h-3.5" />
            {ragLoading ? '检索中...' : '双路检索'}
          </button>
        </div>

        {ragResult && (
          <div className="space-y-3 mt-4">
            <div className="bg-purple-50/70 border border-purple-200 rounded-lg p-3 text-xs">
              <div className="font-semibold text-purple-900 mb-1">
                Query 改写结果（耗时 {String(ragResult.latency_ms)} ms · 后端:{' '}
                {String(ragResult.reranker_backend)}）
              </div>
              <ul className="list-disc pl-4 space-y-0.5 text-purple-800">
                {rewrites.map((rq, i) => (
                  <li key={i}>{rq}</li>
                ))}
              </ul>
            </div>

            <div className="space-y-2 max-h-96 overflow-y-auto">
              {candidates.map((item, idx) => {
                const chunk = item.chunk as Record<string, unknown>;
                return (
                  <div key={idx} className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs">
                    <div className="flex items-center justify-between font-semibold text-slate-800">
                      <span>
                        #{idx + 1} {String(chunk.city)} · {String(chunk.section)}
                      </span>
                      <span className="font-mono text-[11px] bg-purple-100 text-purple-800 px-2 py-0.5 rounded">
                        Rerank: {Number(item.rerank_score).toFixed(4)}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1 font-mono">
                      Vector Rank: #{String(item.vector_rank ?? '-')} | BM25 Rank: #
                      {String(item.bm25_rank ?? '-')} | RRF: {Number(item.rrf_score).toFixed(4)}
                    </div>
                    <p className="text-slate-700 mt-1.5 line-clamp-3 leading-relaxed">
                      {String(chunk.content)}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* FastMCP Tool Inspector */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
        <div className="flex items-center gap-2 mb-3">
          <Wrench className="w-5 h-5 text-teal-600" />
          <h2 className="text-sm font-bold text-slate-900">
            FastMCP 工具层独立联调（统一 Pydantic Schema + Redis 缓存与降级兜底）
          </h2>
        </div>

        <div className="grid grid-cols-3 gap-2 mb-3">
          <select
            value={toolName}
            onChange={(e) => setToolName(e.target.value)}
            className="text-xs px-3 py-2 border border-slate-200 rounded-lg bg-white"
          >
            <option value="amap_poi_search">amap_poi_search (高德POI)</option>
            <option value="amap_route_plan">amap_route_plan (路径耗时)</option>
            <option value="weather_forecast">weather_forecast (天气预报)</option>
            <option value="intercity_ticket_query">intercity_ticket_query (高铁车票)</option>
          </select>
          <input
            type="text"
            value={toolCity}
            onChange={(e) => setToolCity(e.target.value)}
            placeholder="城市（如：杭州）"
            className="text-xs px-3 py-2 border border-slate-200 rounded-lg"
          />
          <input
            type="text"
            value={toolKw}
            onChange={(e) => setToolKw(e.target.value)}
            placeholder="关键词"
            disabled={toolName !== 'amap_poi_search'}
            className="text-xs px-3 py-2 border border-slate-200 rounded-lg disabled:bg-slate-100"
          />
        </div>

        <button
          type="button"
          onClick={handleInvokeTool}
          disabled={toolLoading}
          className="inline-flex items-center gap-1.5 bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold px-4 py-2 rounded-lg"
        >
          <Compass className="w-3.5 h-3.5" />
          {toolLoading ? '调用中...' : '调用 MCP 工具'}
        </button>

        {toolResult && (
          <pre className="mt-4 p-3.5 bg-slate-900 text-emerald-300 text-[11px] rounded-xl overflow-auto max-h-96 font-mono">
            {JSON.stringify(toolResult, null, 2)}
          </pre>
        )}
      </div>
    </div>
  );
};
