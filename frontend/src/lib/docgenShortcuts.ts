// frontend/src/lib/docgenShortcuts.ts
// Streamlit版 _DOC_SHORTCUTS (document.py:317-377) を React 側に移植したもの。
export type DocgenMode =
  | "要約"
  | "生成"
  | "校正"
  | "変換"
  | "抽出"
  | "ブラッシュアップ";

export interface DocgenShortcut {
  label: string;
  mode: DocgenMode;
  caption: string;
  template: string;
  help: string[];
}

export const DOC_SHORTCUTS: DocgenShortcut[] = [
  {
    label: "📝 要約する",
    mode: "要約",
    caption: "議事録やメモを決定事項・ToDo付きで短くまとめます",
    template:
      "この文章を、概要・決定事項・主な議論・ToDo・次回予定の形式で要約してください",
    help: [
      "長い議事録も構造化して短くまとめます。",
      "「決定事項だけ」「3行で」のように指定もできます。",
    ],
  },
  {
    label: "✉️ 文案を作る",
    mode: "生成",
    caption:
      "メール・案内文・提案書などの下書きを作成します → 例：保護者向け案内、お礼メール",
    template:
      'この内容をもとに、「保護者向けの案内文」を作成してください（トーン：丁寧）',
    help: [
      "「」内を用途に書き換えてください。",
      "トーンや宛先を追加するとより自然な文書になります。",
    ],
  },
  {
    label: "✏️ 校正する",
    mode: "校正",
    caption: "誤字脱字・文法・読みやすさをチェックして修正版を出します",
    template:
      "この文章の誤字脱字・文法・読みやすさを確認し、修正版と修正ポイントを出してください",
    help: [
      "誤字脱字だけでなく、文法や読みやすさもチェックします。",
      "「敬語に統一」などの指定も可能です。",
    ],
  },
  {
    label: "🔄 変換する",
    mode: "変換",
    caption: "文章の形式を変換します → 例：箇条書きに、敬語に、短くまとめる",
    template: 'この文章を「箇条書き」に変換してください',
    help: [
      "「」内を変換先の形式に書き換えてください。",
      "「敬語に」「要点だけ3行で」なども可能です。",
    ],
  },
  {
    label: "🔎 抽出する",
    mode: "抽出",
    caption: "文章からToDo・日付・担当者・数値などを自動で抜き出します",
    template:
      "この文章から、ToDo・担当者・期限・重要な数値を抜き出してください",
    help: ["ToDo・日付・担当者・金額など、指定した項目を自動で抜き出します。"],
  },
  {
    label: "🧩 ブラッシュアップする",
    mode: "ブラッシュアップ",
    caption: "複数文書と追加指示を統合し、新しい1本の文書として作り直します",
    template:
      "以下の複数資料と追加指示を統合し、矛盾点を整理したうえで新版文書を作成してください",
    help: [
      "壁打ちで要件を固めたあと、最後に指示文を編集して実行できます。",
      "複数資料の差分や不足点は『要確認』として明記します。",
    ],
  },
];

export const UPLOAD_ACCEPT = ".txt,.md,.csv,.tsv,.pdf,.docx,.xlsx,.xls";
