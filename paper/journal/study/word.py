"""Build an editable companion from the final TeX and its resolved references."""
import re,subprocess,zipfile
from pathlib import Path
from xml.dom import minidom
from itertools import count

s=Path('manuscript.tex').read_text()
aux=Path('build/manuscript.aux').read_text()
labels=dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{(\d+)\}',aux))
s=re.sub(r'\\ref\{([^}]+)\}',lambda m: labels[m[1]],s)
s=re.sub(r'\\label\{[^}]+\}|\\FloatBarrier|\\maketitle','',s)
s=s[s.index(r'\begin{document}'):]
title=re.search(r'\\title\{\\bfseries ([^}]+)',Path('manuscript.tex').read_text())[1]
s=s.replace(r'\begin{document}',r'\begin{center}\textbf{\Large '+title+r'}\end{center}'+'\n\n')
s=s.replace(r'\begin{abstract}',r'\begin{center}\textbf{Abstract}\end{center}'+'\n\n').replace(r'\end{abstract}','')
s=s.replace(r'\begin{thebibliography}{99}',r'\section*{References}').replace(r'\end{thebibliography}','')
s=s.replace(r'\end{document}','')
cit=count(1)
s=re.sub(r'\\bibitem\{.*?\}',lambda m:'\n\n['+str(next(cit))+'] ',s)
sections=[0,0,0]
def number(m):
    i=m[1].count('sub')
    sections[i]+=1
    for j in range(i+1,3): sections[j]=0
    return '\\'+m[1]+'{'+'.'.join(map(str,sections[:i+1]))+'  '
s=re.sub(r'\\((?:sub)*section)\{',number,s)
eq=count(1)
s=re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}',lambda m:'\n\n$$'+m[1].strip()+r'\qquad ('+str(next(eq))+')$$\n\n',s,flags=re.S)
for name in ('table','figure'):
    nn=count(1)
    def cap(m):
        body=m[1].replace(r'\centering','').replace(r'\small','')
        text=re.search(r'\\caption\{(.*)\}',body)[1]
        body=re.sub(r'\\caption\{.*\}','',body).strip()
        caption='\n\n\\textbf{'+name.title()+' '+str(next(nn))+'.} '+text+'\n\n'
        if name=='table':
            body=re.sub(r'\\cmidrule.*','',body)
            return caption+body+'\n\n'
        return r'\begin{center}'+re.sub(r'width=.*?\]',r'width=6.05in]',body)+r'\end{center}'+caption
    s=re.sub(r'\\begin\{'+name+r'\}\[.*?\](.*?)\\end\{'+name+r'\}',cap,s,flags=re.S)
s=s.replace(r'\section*{',r'\section{')
Path('build/word.tex').write_text(s)
subprocess.run(['pandoc','build/word.tex','--from=latex','-o','build/base.docx'],check=True)
def insert(doc,parent,tag,**values):
    item=doc.createElement('w:'+tag)
    for k,v in values.items(): item.setAttribute('w:'+k,v)
    parent.appendChild(item)
    return item
def prop(doc,el,tag):
    for child in el.childNodes:
        if child.nodeName=='w:'+tag: return child
    item=doc.createElement('w:'+tag)
    el.insertBefore(item,el.firstChild)
    return item
def text(p):return ''.join(t.firstChild.data for t in p.getElementsByTagName('w:t') if t.firstChild)
with zipfile.ZipFile('build/base.docx') as z,zipfile.ZipFile('manuscript.docx','w',zipfile.ZIP_DEFLATED) as dest:
    for name in z.namelist():
        data=z.read(name)
        if name=='word/document.xml':
            doc=minidom.parseString(data)
            for sec in doc.getElementsByTagName('w:sectPr'):
                size=prop(doc,sec,'pgSz')
                size.setAttribute('w:w','11906')
                size.setAttribute('w:h','16838')
                margins=prop(doc,sec,'pgMar')
                for k in ['left','right','top','bottom']: margins.setAttribute('w:'+k,'1440')
            for p in doc.getElementsByTagName('w:p'):
                t=text(p)
                style=prop(doc,p,'pPr')
                istitle=t==title
                caption=bool(re.match(r'(Table|Figure) \d+\.',t))
                if istitle or t=='Abstract' or p.getElementsByTagName('w:drawing'):
                    insert(doc,style,'jc',val='center')
                    insert(doc,style,'keepNext')
                if caption:
                    insert(doc,style,'keepLines')
                    if t.startswith('Table'): insert(doc,style,'keepNext')
                if istitle or caption or t=='Abstract':
                    for run in p.getElementsByTagName('w:r'):
                        prop(doc,prop(doc,run,'rPr'),'sz').setAttribute('w:val','34' if istitle else '20')
            for table in doc.getElementsByTagName('w:tbl'):
                for tr in table.getElementsByTagName('w:tr'):
                    insert(doc,prop(doc,tr,'trPr'),'cantSplit')
                for p in table.getElementsByTagName('w:p'):
                    style=prop(doc,p,'pPr')
                    insert(doc,style,'spacing',before='40',after='40')
                    for run in p.getElementsByTagName('w:r'): prop(doc,prop(doc,run,'rPr'),'sz').setAttribute('w:val','18')
            print(len(doc.getElementsByTagName('w:tbl')),'tables',len(doc.getElementsByTagName('w:drawing')),'images',len(doc.getElementsByTagName('m:oMathPara')),'equations')
            data=doc.toxml(encoding='UTF-8')
        if name=='word/styles.xml':
            doc=minidom.parseString(data)
            for style in doc.getElementsByTagName('w:style'):
                if style.getAttribute('w:styleId')=='Normal':
                    r=prop(doc,style,'rPr')
                    insert(doc,r,'rFonts',ascii='Times New Roman',hAnsi='Times New Roman')
                    insert(doc,r,'sz',val='22')
            data=doc.toxml(encoding='UTF-8')
        dest.writestr(name,data)
