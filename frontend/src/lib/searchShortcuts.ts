// frontend/src/lib/searchShortcuts.ts
// Streamlit版で定義されていた 4 つのショートカットを React 側に移植したもの。
export const SEARCH_MODES = ["全文書", "規程のみ", "議事録のみ", "マニュアルのみ"] as const;
export type SearchMode = (typeof SEARCH_MODES)[number];

export interface SearchShortcut {
  label: string;
  caption: string;
  template: string;
  searchMode: SearchMode;
  help: string[];
}

export const SEARCH_SHORTCUTS: SearchShortcut[] = [
  {
    label: "📖 規程を調べる",
    caption: "調べたいことを入力 → 例：出張旅費、有給申請",
    template:
      "私の会社の「休暇」制度について、該当する規程の条文と根拠を教えてください",
    searchMode: "規程のみ",
    help: [
      "具体的なキーワードを入れるほど正確になります。",
      "「出張旅費 上限 2024年度」のように、年度や条件を足すのもおすすめです。",
    ],
  },
  {
    label: "📋 議事録を探す",
    caption: "話題やキーワードで過去の会議を検索 → 例：予算見直し、人事異動",
    template:
      "私の会社の「社員教育制度」について、関連する議事録の内容と決定事項を教えてください",
    searchMode: "議事録のみ",
    help: [
      "会議名が分からなくてもOK。",
      "「予算見直しについて話した会議」のように、話題で検索できます。",
    ],
  },
  {
    label: "📚 マニュアルを確認",
    caption: "知りたい手順や操作を入力 → 例：経費精算の出し方、ログイン方法",
    template: "「経費精算の出し方」について、マニュアルの該当箇所を教えてください",
    searchMode: "マニュアルのみ",
    help: [
      "操作手順や業務フローを調べたいときに。",
      "「経費精算」「出張申請」などの動作を入力してください。",
    ],
  },
  {
    label: "🔍 なんでも検索",
    caption: "規程・議事録・マニュアルすべてから横断検索 → 例：テレワーク、コンプラ",
    template: "「テレワーク」について、関連する情報を教えてください",
    searchMode: "全文書",
    help: [
      "どのカテゴリか分からないときはこちら。",
      "すべての文書から横断的に探します。",
    ],
  },
];

// API モード値（rag_direct.direct_ask に渡す）。
// "search" = 通常検索, "deep_search" = 深掘り検索, "inquiry" = 問い合わせ
export type AnswerMode = "search" | "deep_search" | "inquiry" | "deep_inquiry";
