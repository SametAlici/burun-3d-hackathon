/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        teal: { DEFAULT: "#3b7a86", dark: "#2c5f69", light: "#e3eef0" },
        ink: "#16212b",
        mist: "#f3f6f8",
        line: "#dfe5ea",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      borderRadius: { card: "16px" },
    },
  },
  plugins: [],
};
