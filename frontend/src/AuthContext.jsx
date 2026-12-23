import { useCallback, useMemo, useState } from "react";
import { AuthContext } from "./authContext.js";
import { API_BASE } from "./speakerReviewApi.js";

const LOCAL_DEVELOPMENT = import.meta.env.DEV;

export function AuthProvider({ children }) {
  const [accessToken, setAccessToken] = useState(null);
  const [username, setUsername] = useState(null);
  const isLocalDevelopment = LOCAL_DEVELOPMENT;

  const login = useCallback(async (credentials) => {
    const response = await fetch(`${API_BASE}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(credentials),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.detail || "Sign-in failed. Please try again.");
    }
    if (typeof result.access_token !== "string" || !result.access_token) {
      throw new Error("The sign-in response did not contain an access token.");
    }
    setAccessToken(result.access_token);
    setUsername(result.username || credentials.username);
  }, []);

  const logout = useCallback(() => {
    setAccessToken(null);
    setUsername(null);
  }, []);

  const getAccessTokenSilently = useCallback(async () => {
    if (isLocalDevelopment) return "local-development";
    if (!accessToken) throw new Error("Please sign in to continue.");
    return accessToken;
  }, [accessToken, isLocalDevelopment]);

  const value = useMemo(() => ({
    getAccessTokenSilently,
    isAuthenticated: isLocalDevelopment || Boolean(accessToken),
    isLoading: false,
    isLocalDevelopment,
    login,
    logout,
    user: isLocalDevelopment
      ? { sub: "local-development" }
      : username
        ? { sub: username, name: username }
        : null,
  }), [
    accessToken,
    getAccessTokenSilently,
    isLocalDevelopment,
    login,
    logout,
    username,
  ]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
