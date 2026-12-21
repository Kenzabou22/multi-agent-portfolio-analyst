"""
Génère le schéma du graphe LangGraph.

  python generate_graph.py

Produit dans le dossier docs/ :
  - graph.mmd : code Mermaid (collable dans le README GitHub, dev.to, mermaid.live)
  - graph.png : image (nécessite internet, utilise le service mermaid.ink)
"""
from pathlib import Path

from portfolio_agents import graph  # le graphe compilé

docs = Path(__file__).resolve().parent / "docs"
docs.mkdir(exist_ok=True)

drawable = graph.get_graph()

# 1) Code Mermaid (toujours disponible, hors ligne)
mermaid = drawable.draw_mermaid()
(docs / "graph.mmd").write_text(mermaid, encoding="utf-8")
print("Mermaid sauvegardé :", docs / "graph.mmd")
print(mermaid)

# 2) Image PNG (si internet disponible)
try:
    png = drawable.draw_mermaid_png()
    (docs / "graph.png").write_bytes(png)
    print("Image sauvegardée :", docs / "graph.png")
except Exception as e:
    print(f"PNG non généré ({type(e).__name__}). Collez docs/graph.mmd sur https://mermaid.live pour exporter l'image.")
