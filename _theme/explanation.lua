-- Two kinds of block carry the handout's prose:
--   ::: {.explanation}            the student-facing textbook prose under every slide
--   ::: {.callout-note .go-deeper} the collapsible "Go deeper" folds with the formal detail
-- In the deck (revealjs) the explanation becomes the slide's speaker notes and the go-deeper
-- folds are dropped, so a slide is only its visual, title, key idea, equations and code.
-- Every other format keeps both as they are.
--
-- Part dividers (level-1 headings) are dark slides in the deck: the break between parts is unmistakable,
-- and the theme sets any text on them in italics (henry_baker.scss, section.part).
local DARK = '#1f2933'

function Header(el)
  if el.level ~= 1 or not quarto.doc.is_format('revealjs') then return nil end
  el.classes:insert('part')
  el.attributes['background-color'] = DARK
  return el
end

function Div(el)
  if not quarto.doc.is_format('revealjs') then return nil end
  if el.classes:includes('go-deeper') then return {} end
  if el.classes:includes('explanation') then
    -- a heading inside notes would open a <section> that the speaker view ignores: make it bold text
    local content = el.content:walk({
      Header = function(h) return pandoc.Para({pandoc.Strong(h.content)}) end,
    })
    return pandoc.Div(content, pandoc.Attr('', {'notes'}))
  end
end
