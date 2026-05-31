"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const tabs = [
  { href: "/search", label: "1. 検索（RAG）", icon: "🔍" },
  { href: "/docgen", label: "2. 文書生成", icon: "✏️" },
  { href: "/analysis", label: "3. 解析", icon: "📊" },
  { href: "/admin", label: "管理", icon: "🛠" },
];

export default function Navigation() {
  const pathname = usePathname();

  return (
    <nav className="border-b border-gray-200 bg-white shadow-sm">
      <div className="mx-auto max-w-7xl px-4">
        <div className="flex h-16 items-center gap-3">
          <span className="mr-5 text-xl font-bold text-gray-800">
            🤖 DX支援AIポータル
          </span>
          <div className="flex gap-1">
            {tabs.map((tab) => {
              const active = pathname.startsWith(tab.href);
              return (
                <Link
                  key={tab.href}
                  href={tab.href}
                  className={`rounded-md px-5 py-2.5 text-base font-semibold transition-colors ${active
                      ? "bg-blue-600 text-white"
                      : "text-gray-600 hover:bg-gray-100 hover:text-gray-900"
                    }`}
                >
                  {tab.icon} {tab.label}
                </Link>
              );
            })}
          </div>
        </div>
      </div>
    </nav>
  );
}
