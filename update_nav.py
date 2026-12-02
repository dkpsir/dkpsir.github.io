import os
import re

NAV_PLACEHOLDER = '<div id="nav-placeholder"></div>'

FETCH_SCRIPT = """
<script>
(function () {
  const target = document.getElementById('nav-placeholder');
  if (!target) return;
  fetch('/navbar.html')
    .then(response => {
      if (!response.ok) throw new Error('Navbar fetch failed');
      return response.text();
    })
    .then(data => {
      target.innerHTML = data;
    })
    .catch(() => {
      target.innerHTML = '<nav class="common-nav"><a href="/index.html">Home</a></nav>';
    });
})();
</script>
"""

updated_count = 0

print("Scanning folders and updating HTML files...")

for root, dirs, files in os.walk("."):
    for file in files:
        if file.endswith(".html") and file.lower() != "navbar.html":
            file_path = os.path.join(root, file)

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            original = content

            # 1. Ensure #nav-placeholder exists inside <header> (or create <header> after <body>)
            if "nav-placeholder" not in content:
                if re.search(r"<header\b[^>]*>", content, flags=re.IGNORECASE):
                    content = re.sub(
                        r"(<header\b[^>]*>)",
                        r"\1\n    " + NAV_PLACEHOLDER,
                        content,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                elif re.search(r"<body\b[^>]*>", content, flags=re.IGNORECASE):
                    content = re.sub(
                        r"(<body\b[^>]*>)",
                        r"\1\n<header>\n    " + NAV_PLACEHOLDER + "\n</header>",
                        content,
                        count=1,
                        flags=re.IGNORECASE,
                    )

            # 2. Ensure the navbar fetch script is present before </body>
            if "/navbar.html" not in content and re.search(r"</body>", content, flags=re.IGNORECASE):
                content = re.sub(
                    r"</body>",
                    FETCH_SCRIPT + "\n</body>",
                    content,
                    count=1,
                    flags=re.IGNORECASE,
                )

            if content != original:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(content)
                print(f"✔ Updated: {file_path}")
                updated_count += 1

print(f"\nBatch update complete! Total files updated: {updated_count}")
