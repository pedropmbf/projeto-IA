"""Converte os relatorios Markdown em PDF (com as figuras embutidas).

Fluxo: Markdown -> HTML (lib `markdown`, com imagens em base64) -> PDF (Playwright/Chromium).
As imagens referenciadas por `![](...)` sao lidas do disco e embutidas como data URI,
entao o PDF sai completo, com os graficos dentro.

Pre-requisitos (apenas para gerar PDF; nao sao dependencias do produto):
    pip install markdown playwright
    playwright install chromium

Execucao:  python docs/build_pdf.py
Saidas:    docs/*.pdf
"""
import base64
import os
import re

import markdown
from playwright.sync_api import sync_playwright

DIR_DOCS = os.path.dirname(os.path.abspath(__file__))

# (arquivo .md, arquivo .pdf, titulo do documento)
DOCS = [
    ("parte1_relatorio.md", "parte1_relatorio.pdf", "Parte 1 - Sistema Fuzzy"),
    ("parte2_relatorio.md", "parte2_relatorio.pdf", "Parte 2 - IA Evolutiva"),
    ("declaracao_ia.md", "declaracao_ia.pdf", "Declaracao de uso de IA"),
]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 11pt; line-height: 1.5;
       color: #1a1a1a; max-width: 100%; }
h1 { font-size: 20pt; border-bottom: 3px solid #2c5fb3; padding-bottom: 6px; color: #1f3f73; }
h2 { font-size: 15pt; border-bottom: 1px solid #ccc; padding-bottom: 3px; color: #1f3f73;
     margin-top: 22px; }
h3 { font-size: 12.5pt; color: #2c5fb3; margin-top: 16px; }
p { margin: 8px 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 10pt; }
th, td { border: 1px solid #b8b8b8; padding: 5px 8px; text-align: left; vertical-align: top; }
th { background: #eaf0fa; font-weight: 600; }
tr:nth-child(even) td { background: #f7f9fc; }
code { background: #f0f0f0; padding: 1px 4px; border-radius: 3px; font-size: 9.5pt;
       font-family: Consolas, monospace; }
pre { background: #f5f5f5; border: 1px solid #ddd; border-radius: 5px; padding: 10px;
      overflow-x: auto; font-size: 9pt; line-height: 1.35; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #2c5fb3; margin: 10px 0; padding: 4px 14px;
             background: #f4f7fc; color: #333; }
img { max-width: 100%; height: auto; display: block; margin: 12px auto; border: 1px solid #ddd; }
em { color: #555; }
a { color: #2c5fb3; text-decoration: none; }
hr { border: none; border-top: 1px solid #ddd; margin: 18px 0; }
"""


def _embed_imagens(html, base_dir):
    """Substitui src de <img> por data URI base64 (PDF autossuficiente)."""
    def repl(m):
        src = m.group(1)
        if src.startswith("data:") or src.startswith("http"):
            return m.group(0)
        caminho = os.path.normpath(os.path.join(base_dir, src))
        if not os.path.exists(caminho):
            print(f"  [aviso] imagem nao encontrada: {caminho}")
            return m.group(0)
        with open(caminho, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return m.group(0).replace(src, f"data:image/png;base64,{b64}")

    return re.sub(r'<img[^>]*\ssrc="([^"]+)"', repl, html)


def md_para_pdf(page, md_nome, pdf_nome, titulo):
    caminho_md = os.path.join(DIR_DOCS, md_nome)
    with open(caminho_md, encoding="utf-8") as f:
        texto = f.read()

    corpo = markdown.markdown(texto, extensions=["extra", "sane_lists"])
    corpo = _embed_imagens(corpo, DIR_DOCS)
    html = (f"<!DOCTYPE html><html lang='pt-br'><head><meta charset='utf-8'>"
            f"<title>{titulo}</title><style>{CSS}</style></head>"
            f"<body>{corpo}</body></html>")

    page.set_content(html, wait_until="networkidle")
    caminho_pdf = os.path.join(DIR_DOCS, pdf_nome)
    page.pdf(path=caminho_pdf, format="A4", print_background=True,
             margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
    tam = os.path.getsize(caminho_pdf) / 1024
    print(f"  OK  {md_nome} -> {pdf_nome}  ({tam:.0f} KB)")


def main():
    print("Gerando PDFs dos relatorios...")
    with sync_playwright() as p:
        navegador = p.chromium.launch()
        page = navegador.new_page()
        for md_nome, pdf_nome, titulo in DOCS:
            md_para_pdf(page, md_nome, pdf_nome, titulo)
        navegador.close()
    print("Concluido. PDFs em docs/.")


if __name__ == "__main__":
    main()
