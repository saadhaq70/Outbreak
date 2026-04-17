import requests
from bs4 import BeautifulSoup
import urllib3
urllib3.disable_warnings()

url = 'https://idsp.mohfw.gov.in/index4.php?lang=1&level=0&linkid=406&lid=3689'
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
}

print(f"Fetching {url}")
r = requests.get(url, headers=headers, verify=False)
print(f"Status code: {r.status_code}")

soup = BeautifulSoup(r.text, 'html.parser')
links = soup.find_all('a')
print(f"Found {len(links)} links on the page.")

valid_links = []
years = [str(y) for y in range(2012, 2026)]

for a in links:
    href = a.get('href')
    text = a.get_text(strip=True)
    if href and any(y in text for y in years):
        valid_links.append((text, href))

print(f"Links matching year range: {len(valid_links)}")
if valid_links:
    for t, h in valid_links[:10]:
        print(f" - {t}: {h}")
else:
    # Print out some table headers or text to understand the page structure
    tables = soup.find_all('table')
    print(f"Found {len(tables)} tables")
    if tables:
        for i, t in enumerate(tables[:2]):
            print(f"Table {i} words:", " ".join(t.get_text(strip=True).split()[:20]))

    print("Page title:", soup.title.string if soup.title else "No title")
    print("Page text snippet:", " ".join(soup.get_text(strip=True).split()[:50]))
