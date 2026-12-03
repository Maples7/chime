cask "chime" do
  arch arm: "arm64"

  version "0.28.3"
  sha256 "b8907a8f307f6c6e8cfa82abae9260c898479c96e91ee6a1df9669f229bd6473"

  url "https://github.com/tyrchen/chime/releases/download/v#{version}/Chime-v#{version}-macos-#{arch}.pkg",
      verified: "github.com/tyrchen/chime/"
  name "Chime"
  desc "100% offline Apple Silicon neural Chinese Pinyin IME & bilingual voice dictation"
  homepage "https://tyrchen.github.io/chime/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :sonoma"
  depends_on arch: :arm64

  pkg "Chime-v#{version}-macos-#{arch}.pkg"

  uninstall pkgutil: "app.tyrchen.inputmethod.Chime.pkg",
            quit:    "app.tyrchen.inputmethod.Chime"

  zap trash: [
    "~/Library/Application Support/Chime",
    "~/Library/Input Methods/Chime.app",
    "~/Library/Preferences/app.tyrchen.inputmethod.Chime.plist",
  ]
end
