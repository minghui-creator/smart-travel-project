import React, { useMemo, useState } from 'react';
import { BookOpenCheck, ChevronDown, ChevronUp, Copy, Check } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface Props {
  markdown: string;
  onSelectCitation: (citationIndex: number) => void;
  onOpenCitationsTab?: () => void;
}

const REF_SECTION_REGEX = /\n##\s*(?:[五四六546][、.\s]*)?(?:引用溯源列表|引用溯源|参考资料|References)[^\n]*/i;

export const CitedMarkdownReport: React.FC<Props> = ({
  markdown,
  onSelectCitation,
  onOpenCitationsTab,
}) => {
  const [showInlineRefs, setShowInlineRefs] = useState(false);
  const [copied, setCopied] = useState(false);

  const { bodyMd, refsMd, refCount } = useMemo(() => {
    const match = REF_SECTION_REGEX.exec(markdown);
    if (!match || match.index === undefined) {
      return { bodyMd: markdown, refsMd: '', refCount: 0 };
    }
    const body = markdown.slice(0, match.index).trimEnd();
    const refs = markdown.slice(match.index).trim();
    const count = (refs.match(/^\s*[-*]\s*(?:\*\*\[|\[\d)/gm) || []).length;
    return { bodyMd: body, refsMd: refs, refCount: count };
  }, [markdown]);

  const toCitedLinks = (src: string) =>
    src.replace(/\[(\d{1,2})\](?!\()/g, '[$1](#cite-$1)');

  const displayedMd = useMemo(
    () => toCitedLinks(showInlineRefs && refsMd ? `${bodyMd}\n\n${refsMd}` : bodyMd),
    [bodyMd, refsMd, showInlineRefs],
  );

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(showInlineRefs && refsMd ? `${bodyMd}\n\n${refsMd}` : bodyMd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard permission errors
    }
  };

  return (
    <div className="markdown-body bg-white border border-slate-200 rounded-xl p-6 shadow-sm">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            if (href && href.startsWith('#cite-')) {
              const num = Number(href.replace('#cite-', ''));
              return (
                <button
                  type="button"
                  onClick={() => onSelectCitation(num)}
                  className="inline-flex items-center justify-center mx-0.5 px-1.5 py-0.5 text-[11px] leading-none font-semibold bg-teal-50 text-teal-700 border border-teal-200 hover:bg-teal-600 hover:text-white hover:border-teal-600 rounded transition align-baseline cursor-pointer"
                  title={`点击在右侧查看溯源证据 [${num}]`}
                >
                  [{children}]
                </button>
              );
            }
            return (
              <a href={href} target="_blank" rel="noreferrer" className="text-teal-600 underline">
                {children}
              </a>
            );
          },
        }}
      >
        {displayedMd}
      </ReactMarkdown>

      {refsMd && (
        <div className="mt-6 pt-3.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <div className="flex items-center gap-1.5">
            <BookOpenCheck className="w-3.5 h-3.5 text-teal-600 shrink-0" />
            <span>
              共 {refCount || '多'} 条引用证据已收纳至右侧面板（点击正文 <code className="text-teal-700">[1]</code> 角标可自动定位）
            </span>
            {onOpenCitationsTab && (
              <button
                type="button"
                onClick={onOpenCitationsTab}
                className="text-teal-700 hover:text-teal-900 font-semibold underline underline-offset-2 ml-1"
              >
                去右侧查看
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50 transition text-[11px]"
              title={showInlineRefs ? '复制含引用清单的完整报告' : '复制纯净行程报告'}
            >
              {copied ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-3 h-3" />}
              {copied ? '已复制' : '复制报告'}
            </button>
            <button
              type="button"
              onClick={() => setShowInlineRefs((prev) => !prev)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50 transition text-[11px]"
            >
              {showInlineRefs ? (
                <>
                  <ChevronUp className="w-3 h-3" />
                  收起文末引用
                </>
              ) : (
                <>
                  <ChevronDown className="w-3 h-3" />
                  按需展开文末引用
                </>
              )}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
