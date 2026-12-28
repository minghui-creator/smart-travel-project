import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface Props {
  markdown: string;
  onSelectCitation: (citationIndex: number) => void;
}

export const CitedMarkdownReport: React.FC<Props> = ({ markdown, onSelectCitation }) => {
  // Convert [1], [2] inline citations into clean markdown links [1](#cite-1) without nested code tags
  const transformed = markdown.replace(/\[(\d{1,2})\](?!\()/g, '[$1](#cite-$1)');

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
                  title={`点击查看溯源证据 [${num}]`}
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
        {transformed}
      </ReactMarkdown>
    </div>
  );
};
