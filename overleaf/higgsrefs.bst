%% higgsrefs.bst
%% BibTeX style reproducing the reference notation of the ATLAS Higgs-boson
%% discovery paper (arXiv:1207.7214, Phys. Lett. B 716 (2012) 1):
%%
%%   A. B. Author and C. D. Author, \emph{Title}, Journal \textbf{vol} (year) page.
%%   Some Collaboration, A. Author et al., \emph{Title}, Journal \textbf{vol} (year) page.
%%   A. Author, \emph{Book title}. Publisher, Address, 2nd ed., year.
%%
%% References are numbered in order of first citation. Works with natbib and
%% therefore with REVTeX 4.2. Supported entry types: article, book,
%% incollection, inproceedings, phdthesis, mastersthesis, techreport, misc.
%% Extra fields: collaboration, doi, eprint, primaryclass.

ENTRY
  { address author booktitle collaboration doi edition editor eprint
    howpublished institution journal note number pages primaryclass
    publisher school title volume year }
  {}
  { label }

STRINGS { s t }
INTEGERS { nameptr namesleft numnames }

FUNCTION {not} { { #0 } { #1 } if$ }
FUNCTION {and} { 'skip$ { pop$ #0 } if$ }

% acc piece  ->  "acc, piece"   (an empty acc or piece adds no comma)
FUNCTION {add.comma}
{ duplicate$ empty$
    { pop$ }
    { swap$ duplicate$ empty$
        { pop$ }
        { ", " * swap$ * }
      if$
    }
  if$
}

FUNCTION {output.bibitem}
{ newline$
  "\bibitem{" write$
  cite$ write$
  "}" write$
  newline$
}

FUNCTION {fin.entry}
{ "." * write$
  newline$
}

% "A. B. Last", "A and B", "A, B, and C"; "and others" becomes "et al."
FUNCTION {format.names}
{ 's :=
  #1 'nameptr :=
  s num.names$ 'numnames :=
  numnames 'namesleft :=
    { namesleft #0 > }
    { s nameptr "{f.~}{vv~}{ll}{, jj}" format.name$ 't :=
      nameptr #1 >
        { namesleft #1 >
            { ", " * t * }
            { numnames #2 >
                { "," * }
                'skip$
              if$
              t "others" =
                { " et~al." * }
                { " and " * t * }
              if$
            }
          if$
        }
        't
      if$
      nameptr #1 + 'nameptr :=
      namesleft #1 - 'namesleft :=
    }
  while$
}

FUNCTION {format.authors}
{ collaboration empty$
    { author empty$
        { editor empty$
            { "" }
            { editor format.names ", ed." * }
          if$
        }
        { author format.names }
      if$
    }
    { collaboration
      author empty$
        'skip$
        { ", " * author format.names * }
      if$
    }
  if$
}

FUNCTION {format.title}
{ title empty$
    { "" }
    { "\emph{" title * "}" * }
  if$
}

% "1404--1406" -> "1404"
FUNCTION {first.page}
{ 't :=
  ""
    { t empty$ not
      t #1 #1 substring$ "-" = not
      and
    }
    { t #1 #1 substring$ *
      t #2 global.max$ substring$ 't :=
    }
  while$
}

% Journal \textbf{vol} no.~N, (year) page    (linked to the DOI when given)
FUNCTION {format.journal.ref}
{ journal empty$
    { "" }
    { journal
      volume empty$
        'skip$
        { " \textbf{" * volume * "}" * }
      if$
      number empty$
        'skip$
        { " no.~" * number * "," * }
      if$
      year empty$
        'skip$
        { " (" * year * ")" * }
      if$
      pages empty$
        'skip$
        { " " * pages first.page * }
      if$
      doi empty$
        'skip$
        { "\href{https://doi.org/" doi * "}{" * swap$ * "}" * }
      if$
    }
  if$
}

FUNCTION {format.eprint}
{ eprint empty$
    { "" }
    { "arXiv:" eprint *
      primaryclass empty$
        'skip$
        { " [" * primaryclass * "]" * }
      if$
    }
  if$
}

% Publisher, Address, 2nd ed., year
FUNCTION {format.publisher}
{ ""
  publisher empty$ { "" } { publisher } if$
  add.comma
  address empty$ { "" } { address } if$
  add.comma
  edition empty$ { "" } { edition "~ed." * } if$
  add.comma
  year empty$ { "" } { year } if$
  add.comma
}

FUNCTION {add.note}
{ note empty$
    'skip$
    { ". " * note * }
  if$
}

FUNCTION {article}
{ output.bibitem
  format.authors
  format.title add.comma
  format.journal.ref add.comma
  format.eprint add.comma
  add.note
  fin.entry
}

FUNCTION {book}
{ output.bibitem
  format.authors
  format.title add.comma
  ". " * format.publisher *
  add.note
  fin.entry
}

FUNCTION {incollection}
{ output.bibitem
  format.authors
  title empty$ { "" } { "\emph{``" title * "''}" * } if$
  add.comma
  booktitle empty$ { "" } { "in \emph{" booktitle * "}" * } if$
  add.comma
  editor empty$ { "" } { editor format.names ", ed." * } if$
  add.comma
  pages empty$ { "" } { "p.~" pages first.page * } if$
  add.comma
  ". " * format.publisher *
  add.note
  fin.entry
}

FUNCTION {inproceedings} { incollection }

FUNCTION {phdthesis}
{ output.bibitem
  format.authors
  format.title add.comma
  ". PhD thesis" *
  school empty$ { "" } { school } if$
  add.comma
  year empty$ { "" } { year } if$
  add.comma
  add.note
  fin.entry
}

FUNCTION {mastersthesis}
{ output.bibitem
  format.authors
  format.title add.comma
  ". MSc thesis" *
  school empty$ { "" } { school } if$
  add.comma
  year empty$ { "" } { year } if$
  add.comma
  add.note
  fin.entry
}

% Authors, \emph{Title}, REPORT-NUMBER (year), arXiv:xxxx.xxxxx [hep-ex]
FUNCTION {misc}
{ output.bibitem
  format.authors
  format.title add.comma
  howpublished empty$
    { institution empty$ { "" } { institution } if$ }
    { howpublished }
  if$
  number empty$
    'skip$
    { duplicate$ empty$ { pop$ number } { " " * number * } if$ }
  if$
  year empty$
    'skip$
    { duplicate$ empty$ { pop$ "(" year * ")" * } { " (" * year * ")" * } if$ }
  if$
  add.comma
  format.eprint add.comma
  add.note
  fin.entry
}

FUNCTION {techreport} { misc }
FUNCTION {unpublished} { misc }
FUNCTION {booklet} { misc }
FUNCTION {manual} { misc }
FUNCTION {proceedings} { book }
FUNCTION {inbook} { book }

% REVTeX 4.2 passes its own bookkeeping entries through BibTeX; they must not
% produce a reference.
FUNCTION {control} { skip$ }
FUNCTION {footnote}
{ output.bibitem
  note empty$ { "" } { note } if$
  write$
  newline$
}

FUNCTION {default.type} { misc }

READ

FUNCTION {begin.bib}
{ preamble$ empty$
    'skip$
    { preamble$ write$ newline$ }
  if$
  "\begin{thebibliography}{99}" write$
  newline$
}

EXECUTE {begin.bib}

ITERATE {call.type$}

FUNCTION {end.bib}
{ newline$
  "\end{thebibliography}" write$
  newline$
}

EXECUTE {end.bib}
