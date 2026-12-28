import React, { useState } from 'react';
import { MessageSquareMore, Send } from 'lucide-react';
import { InterruptPayload } from '../types/travel';

interface Props {
  interrupt: InterruptPayload;
  onSubmit: (answers: Record<string, unknown>) => void;
  disabled: boolean;
}

export const HitlClarifyCard: React.FC<Props> = ({ interrupt, onSubmit, disabled }) => {
  const questions = interrupt.questions || [];
  const [selected, setSelected] = useState<Record<string, string>>(() => {
    const init: Record<string, string> = {};
    questions.forEach((q) => {
      if (q.options && q.options.length > 0) {
        init[q.field] = q.options[0];
      }
    });
    return init;
  });
  const [extraNote, setExtraNote] = useState('');

  const handleConfirm = () => {
    onSubmit({
      answers: {
        ...selected,
        extra_note: extraNote.trim(),
      },
    });
  };

  return (
    <div className="bg-amber-50/70 border-2 border-amber-300 rounded-xl p-5 shadow-sm">
      <div className="flex items-start gap-3 mb-4">
        <div className="p-2 bg-amber-100 text-amber-700 rounded-lg">
          <MessageSquareMore className="w-5 h-5" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-sm font-bold text-slate-900">
              人工确认点 #1 · 模糊需求反问澄清 (LangGraph interrupt)
            </h3>
            <span className="text-[11px] bg-amber-200/80 text-amber-900 px-2 py-0.5 rounded-full font-medium">
              断点已持久化
            </span>
          </div>
          <p className="text-xs text-slate-600 mt-0.5">{interrupt.message}</p>
        </div>
      </div>

      <div className="space-y-4">
        {questions.map((q) => (
          <div key={q.field} className="bg-white rounded-lg p-3.5 border border-amber-200/80">
            <label className="block text-xs font-semibold text-slate-800 mb-2">{q.question}</label>
            <div className="flex flex-wrap gap-2 mb-2">
              {q.options.map((opt) => {
                const active = selected[q.field] === opt;
                return (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => setSelected((prev) => ({ ...prev, [q.field]: opt }))}
                    className={`text-xs px-3 py-1.5 rounded-lg border transition ${
                      active
                        ? 'bg-teal-600 text-white border-teal-600 font-medium shadow-sm'
                        : 'bg-slate-50 text-slate-700 border-slate-200 hover:border-teal-400'
                    }`}
                  >
                    {opt}
                  </button>
                );
              })}
            </div>
            <input
              type="text"
              value={selected[q.field] || ''}
              onChange={(e) => setSelected((prev) => ({ ...prev, [q.field]: e.target.value }))}
              placeholder="也可直接输入自定义内容..."
              className="w-full text-xs px-2.5 py-1.5 rounded border border-slate-200 focus:outline-none focus:border-teal-500"
            />
          </div>
        ))}

        <div className="bg-white rounded-lg p-3.5 border border-amber-200/80">
          <label className="block text-xs font-semibold text-slate-800 mb-1.5">
            补充必去景点或避雷偏好（选填）
          </label>
          <input
            type="text"
            value={extraNote}
            onChange={(e) => setExtraNote(e.target.value)}
            placeholder="例如：想去灵隐寺祈福、不爬陡山、酒店靠近地铁站..."
            className="w-full text-xs px-3 py-2 rounded border border-slate-200 focus:outline-none focus:border-teal-500"
          />
        </div>
      </div>

      <div className="mt-4 flex justify-end">
        <button
          type="button"
          disabled={disabled}
          onClick={handleConfirm}
          className="inline-flex items-center gap-2 bg-teal-600 hover:bg-teal-700 disabled:opacity-50 text-white text-xs font-semibold px-4 py-2.5 rounded-lg shadow-sm transition"
        >
          <Send className="w-3.5 h-3.5" />
          确认澄清信息，继续拆解行程大纲
        </button>
      </div>
    </div>
  );
};
