-- Two kinds of block live in the handout only:
--   ::: {.explanation}            the student-facing textbook prose under every slide
--   ::: {.callout-note .go-deeper} the collapsible "Go deeper" folds with the formal detail
-- The deck (revealjs) drops both entirely, so a slide is only its visual, title, key idea, one
-- equation and code; every other format keeps them.
function Div(el)
  if quarto.doc.is_format('revealjs') and
     (el.classes:includes('explanation') or el.classes:includes('go-deeper')) then
    return {}
  end
end
