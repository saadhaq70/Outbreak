import re
from bs4 import BeautifulSoup

html = open('idsp_main.html', encoding='utf-8').read()
soup = BeautifulSoup(html, 'html.parser')

links = soup.find_all('a')
print(f"Total links: {len(links)}")

pdfs = [a.get('href') for a in links if a.get('href') and '.pdf' in a.get('href')]
print(f"PDF links: {len(pdfs)}")
if pdfs:
    print(f"Sample PDF links: {pdfs[:10]}")

for y in range(2009, 2026):
    y_str = str(y)
    y_links = [a for a in links if a.get('href') and y_str in a.get_text()]
    print(f"Year {y}: {len(y_links)} links containing '{y}' in text")
    if y_links:
        print(f"  Samples: {[(a.get_text(strip=True), a.get('href')) for a in y_links[:3]]}")
