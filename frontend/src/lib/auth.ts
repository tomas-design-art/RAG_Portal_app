/**
 * auth.ts — フロントエンド認証ユーティリティ
 *
 * NEXT_PUBLIC_API_KEY 環境変数からAPIキーを読み取り、
 * 認証状態を提供するシンプルなユーティリティ。
 * X-API-Key ヘッダの実際の付与は api.ts が行う。
 *
 * 使用例:
 *   import { isAuthenticated, getAuthError } from "@/lib/auth";
 *   if (!isAuthenticated()) console.warn(getAuthError());
 */

const _API_KEY = process.env.NEXT_PUBLIC_API_KEY ?? "";

/** APIキーが設定されており、認証済み状態かを返す */
export function isAuthenticated(): boolean {
  return _API_KEY.length > 0;
}

/** 現在のAPIキーを返す */
export function getApiKey(): string {
  return _API_KEY;
}

/**
 * 認証エラーメッセージを返す。
 * APIキーが設定済みなら null、未設定なら日本語エラー文字列を返す。
 */
export function getAuthError(): string | null {
  if (_API_KEY) return null;
  return "NEXT_PUBLIC_API_KEY が設定されていません。管理者に問い合わせてください。";
}
