# LaTeX preamble

```latex
\usepackage{graphicx}
\usepackage{microtype}
\usepackage{listings}
\usepackage{amsthm}
\usepackage{etoolbox}
\newtheorem{theorem}{Theorem}
\newtheorem{remark}{Remark}
\newtheorem{example}{Example}
\AtBeginEnvironment{longtable}{\small}
\emergencystretch=4em
\AddToHook{env/titlepage/begin}{\setlength{\parskip}{0pt}\linespread{0.96}\selectfont}
\setlength{\jot}{3pt}
\AtBeginDocument{\floatplacement{figure}{H}}
```
