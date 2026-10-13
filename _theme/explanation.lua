-- Student-facing explanation blocks (::: {.explanation}) live in the handout only.
-- The deck (revealjs) drops them entirely; every other format keeps them.
function Div(el)
  if el.classes:includes('explanation') and quarto.doc.is_format('revealjs') then
    return {}
  end
end
