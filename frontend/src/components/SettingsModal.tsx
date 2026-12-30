import React, { useState } from 'react';
import { KeyRound, Save, X } from 'lucide-react';
import { updateRuntimeKeys } from '../api/client';
import { SystemHealth } from '../types/travel';

interface Props {
  health: SystemHealth | null;
  onClose: () => void;
  onUpdated: (h: SystemHealth) => void;
}

export const SettingsModal: React.FC<Props> = ({ health, onClose, onUpdated }) => {
  const [llmKey, setLlmKey] = useState('');
  const [llmBaseUrl, setLlmBaseUrl] = useState(
    health?.components.llm.base_url || 'https://api.siliconflow.cn/v1',
  );
  const [llmModel, setLlmModel] = useState(
    health?.components.llm.model || 'deepseek-ai/DeepSeek-V4.1-Flash',
  );
  const [amapKey, setAmapKey] = useState('');
  const [saving, setSaving] = useState(false);

  const handleSave = async () => {
    setSaving(true);
    try {
      const updated = await updateRuntimeKeys({
        llm_api_key: llmKey || undefined,
        llm_base_url: llmBaseUrl || undefined,
        llm_model: llmModel || undefined,
        amap_api_key: amapKey || undefined,
        persist_to_env: true,
      });
      onUpdated(updated);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 bg-slate-900/50 backdrop-blur-sm flex items-center justify-center z-50 p-4">
      <div className="bg-white rounded-2xl max-w-lg w-full p-6 shadow-xl border border-slate-200">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <KeyRound className="w-5 h-5 text-teal-600" />
            <h3 className="text-base font-bold text-slate-900">API 密钥与基础设施状态</h3>
          </div>
          <button type="button" onClick={onClose} className="text-slate-400 hover:text-slate-600">
            <X className="w-5 h-5" />
          </button>
        </div>

        {health && (
          <div className="grid grid-cols-2 gap-2 mb-4 text-xs bg-slate-50 p-3 rounded-xl border border-slate-200">
            <div>
              向量库: <strong className="text-slate-800">{health.components.agentic_rag.vector_store}</strong>
            </div>
            <div>
              状态持久化: <strong className="text-slate-800">{health.components.checkpointer.backend}</strong>
            </div>
            <div>
              重排模型: <strong className="text-slate-800">{health.components.agentic_rag.reranker}</strong>
            </div>
            <div>
              缓存后端: <strong className="text-slate-800">{health.components.cache.backend}</strong>
            </div>
          </div>
        )}

        <div className="space-y-3.5 text-xs">
          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              大模型 API Key（SiliconFlow / DeepSeek / 通义千问兼容）
              {health?.components.llm.configured && (
                <span className="ml-2 text-emerald-600 font-normal">
                  已配置 ({health.components.llm.masked_key})
                </span>
              )}
            </label>
            <input
              type="password"
              value={llmKey}
              onChange={(e) => setLlmKey(e.target.value)}
              placeholder="sk-... （仅本地开发模式允许修改写入 .env）"
              className="w-full px-3 py-2 border border-slate-200 rounded-lg focus:outline-none focus:border-teal-500"
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block font-semibold text-slate-700 mb-1">Base URL</label>
              <input
                type="text"
                value={llmBaseUrl}
                onChange={(e) => setLlmBaseUrl(e.target.value)}
                className="w-full px-3 py-2 border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label className="block font-semibold text-slate-700 mb-1">主模型名称</label>
              <input
                type="text"
                value={llmModel}
                onChange={(e) => setLlmModel(e.target.value)}
                className="w-full px-3 py-2 border border-slate-200 rounded-lg"
              />
            </div>
          </div>

          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              高德开放平台 Web 服务 Key（POI / 路径规划 / 天气预报）
              {health?.components.amap_mcp.configured && (
                <span className="ml-2 text-emerald-600 font-normal">
                  已配置 ({health.components.amap_mcp.masked_key})
                </span>
              )}
            </label>
            <input
              type="password"
              value={amapKey}
              onChange={(e) => setAmapKey(e.target.value)}
              placeholder="留空则使用离线城市数据集"
              className="w-full px-3 py-2 border border-slate-200 rounded-lg focus:outline-none focus:border-teal-500"
            />
          </div>
        </div>

        <div className="mt-6 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-100 rounded-lg"
          >
            取消
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white rounded-lg"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? '保存中...' : '保存配置'}
          </button>
        </div>
      </div>
    </div>
  );
};
