"""Build an isolated Mitsuba 3.10 measured plugin with m_reduction initialized.

Windows / Visual Studio C++ only. Does not change the installed Mitsuba wheel.
It downloads official source and header dependencies into --output, creates an
import library from the wheel DLL's full export table, and writes only there.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, os, shutil, struct, subprocess, sys, sysconfig, tempfile, urllib.request

SOURCE='https://raw.githubusercontent.com/mitsuba-renderer/mitsuba3/v3.10.0/src/bsdfs/measured.cpp'
STRUCT='https://github.com/mitsuba-renderer/struct-jit.git'
STRUCT_COMMIT='b4e6b0fd93ae6b3d9f647cf682fe69b9f5c712cd'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--wheel-root',type=Path,default=Path(tempfile.gettempdir())/'mitsuba-rgltest')
p.add_argument('--output',type=Path,default=Path(tempfile.gettempdir())/'office_brdf_normal_repro')
p.add_argument('--vcvars',type=Path,default=Path(r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'))
a=p.parse_args();root=a.wheel_root.resolve();out=a.output.resolve();vc=a.vcvars.resolve()
if os.name!='nt':p.error('requires Windows MSVC')
if any(x in str(vc) for x in '"&|<>'):p.error('unsupported characters in vcvars path')
for required in [vc,root/'mitsuba/mitsuba.dll',root/'mitsuba/include/mitsuba/core/config.h',root/'drjit/drjit-core.lib',root/'drjit/drjit-extra.lib']:
 if not required.exists():raise FileNotFoundError(required)
sys.path.insert(0,str(root));import mitsuba as mi
if mi.__version__!='3.10.0':raise RuntimeError(f'Expected Mitsuba 3.10.0, got {mi.__version__}')
out.mkdir(parents=True,exist_ok=True);deps=out/'deps';deps.mkdir(exist_ok=True)
if not (deps/'nanobind/include/nanobind/intrusive/ref.h').exists() or importlib.util.find_spec('pefile') is None:
 subprocess.run([sys.executable,'-m','pip','install','--target',str(deps),'nanobind==3.1.0','pefile==2024.8.26'],check=True)
sys.path.insert(0,str(deps));import pefile
headers=out/'struct-jit'
if not headers.exists():
 subprocess.run(['git','clone','--quiet',STRUCT,str(headers)],check=True)
 subprocess.run(['git','-C',str(headers),'checkout','--quiet',STRUCT_COMMIT],check=True)
commit=subprocess.check_output(['git','-C',str(headers),'rev-parse','HEAD'],text=True).strip()
if commit!=STRUCT_COMMIT:raise RuntimeError('existing struct-jit checkout differs; refusing to alter it')
with urllib.request.urlopen(SOURCE,timeout=60) as f:source_data=f.read()
if hashlib.sha256(source_data).hexdigest()!='b99272e34cafffad0a9c592f72cadcc9037d1c492489e5a7907d01c56f90842b':raise ValueError('measured.cpp SHA-256 mismatch')
src=source_data.decode('utf-8')
if src.count('int m_reduction;')!=1:raise RuntimeError('upstream source changed')
src=src.replace('int m_reduction;','int m_reduction = 1;')
(out/'measured_fixed.cpp').write_text(src,encoding='utf-8',newline='\n')
print('patched source SHA256',hashlib.sha256(src.encode()).hexdigest(),flush=True)
pe=pefile.PE(str(root/'mitsuba/mitsuba.dll'));exp=pe.DIRECTORY_ENTRY_EXPORT.struct; names=[]
for i in range(exp.NumberOfNames):
 rva=struct.unpack('<I',pe.get_data(exp.AddressOfNames+4*i,4))[0];names.append(pe.get_string_at_rva(rva).decode('ascii'))
(out/'mitsuba.def').write_text('LIBRARY mitsuba.dll\nEXPORTS\n'+'\n'.join(names)+'\n',encoding='ascii')
# Ask vcvars to print its environment; all build commands run without a shell.
raw=subprocess.check_output(f'cmd.exe /d /s /c ""{vc}" >nul && set"',text=True,errors='replace')
env=os.environ.copy();tool_path=None
for line in raw.splitlines():
 if '=' in line and not line.startswith('='):
  k,v=line.split('=',1);env[k]=v
  if k.upper()=='PATH':tool_path=v
if not tool_path:raise RuntimeError('vcvars did not set PATH')
env['PATH']=tool_path
lib_exe=shutil.which('lib.exe',path=tool_path);cl_exe=shutil.which('cl.exe',path=tool_path)
if not lib_exe or not cl_exe: raise RuntimeError('Visual C++ tools not found in vcvars environment')
subprocess.run([lib_exe,'/NOLOGO',f'/DEF:{out/"mitsuba.def"}',f'/OUT:{out/"mitsuba.lib"}','/MACHINE:X64'],cwd=out,env=env,check=True)
plugins=out/'plugins';plugins.mkdir(exist_ok=True)
inc=[root/'mitsuba/include',root/'drjit/include',root/'include',deps/'nanobind/include',headers/'include',Path(sysconfig.get_paths()['include'])]
cmd=[cl_exe,'/nologo','/std:c++17','/O2','/EHsc','/LD','/bigobj']+[f'/I{x}' for x in inc]+[str(out/'measured_fixed.cpp'),f'/Fo{out/"measured_fixed.obj"}','/link',f'/OUT:{plugins/"measured_fixed.dll"}',str(out/'mitsuba.lib'),str(root/'drjit/drjit-core.lib'),str(root/'drjit/drjit-extra.lib')]
subprocess.run(cmd,cwd=out,env=env,check=True)
print('isolated plugin:',plugins/'measured_fixed.dll',flush=True)
