import { useState } from "react";
import axios from "axios";

const API_BASE_URL = "http://127.0.0.1:8000";

export default function AuthPage({ onAuthSuccess }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setMessage("");
    setError("");

    if (mode === "register" && password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setLoading(true);
    try {
      if (mode === "register") {
        const response = await axios.post(`${API_BASE_URL}/auth/register`, {
          email,
          password,
        });
        setMessage(response.data.message || "Account created. Please log in.");
        setMode("login");
        setPassword("");
        setConfirmPassword("");
      } else {
        const response = await axios.post(`${API_BASE_URL}/auth/login`, {
          email,
          password,
        });
        localStorage.setItem("ids_access_token", response.data.access_token);
        onAuthSuccess(response.data.access_token, response.data.user);
      }
    } catch (requestError) {
      setError(
        requestError.response?.data?.detail ||
        "Could not connect to the server. Make sure the FastAPI backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="auth-page">
      <section className="auth-visual">
        <div className="auth-brand">
          <div className="auth-shield">⬡</div>
          <span>ENHANCED IDS</span>
        </div>
        <div className="auth-visual-copy">
          <p className="auth-eyebrow">INTELLIGENT NETWORK SECURITY</p>
          <h1>Detect threats.<br />Understand attacks.</h1>
          <p>
            CNN-BiGRU with Attention, optimized feature selection
            and explainable AI for network intrusion detection.
          </p>
          <div className="auth-points">
            <span>✓ AI-powered detection</span>
            <span>✓ SHAP-based explanations</span>
            <span>✓ Secure user access</span>
          </div>
        </div>
        <div className="auth-visual-footer">ENHANCED INTRUSION DETECTION SYSTEM</div>
      </section>

      <section className="auth-panel">
        <div className="auth-form-wrap">
          <div className="auth-mobile-brand">ENHANCED IDS</div>
          <p className="auth-eyebrow auth-blue">WELCOME</p>
          <h2>{mode === "login" ? "Sign in to your account" : "Create your account"}</h2>
          <p className="auth-subtitle">
            {mode === "login"
              ? "Enter your details to access the security dashboard."
              : "Register with your email to get started."}
          </p>

          <div className="auth-tabs">
            <button
              type="button"
              className={mode === "login" ? "auth-tab active" : "auth-tab"}
              onClick={() => { setMode("login"); setError(""); setMessage(""); }}
            >
              Login
            </button>
            <button
              type="button"
              className={mode === "register" ? "auth-tab active" : "auth-tab"}
              onClick={() => { setMode("register"); setError(""); setMessage(""); }}
            >
              Register
            </button>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            <label htmlFor="auth-email">Email address</label>
            <input
              id="auth-email"
              type="email"
              autoComplete="email"
              placeholder="you@example.com"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              required
            />

            <label htmlFor="auth-password">Password</label>
            <input
              id="auth-password"
              type="password"
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              placeholder="At least 8 characters"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              minLength={8}
              required
            />

            {mode === "register" && (
              <>
                <label htmlFor="auth-confirm-password">Confirm password</label>
                <input
                  id="auth-confirm-password"
                  type="password"
                  autoComplete="new-password"
                  placeholder="Enter your password again"
                  value={confirmPassword}
                  onChange={(event) => setConfirmPassword(event.target.value)}
                  minLength={8}
                  required
                />
              </>
            )}

            {message && <div className="auth-message">{message}</div>}
            {error && <div className="auth-error" role="alert">{error}</div>}

            <button className="auth-submit" type="submit" disabled={loading}>
              {loading
                ? "Please wait..."
                : mode === "login" ? "Login to Dashboard" : "Create Account"}
            </button>
          </form>

          <p className="auth-security-note">
            Your password is stored as a secure hash, not as plain text.
          </p>
        </div>
      </section>
    </main>
  );
}
