@echo off
setlocal
set "framework=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319"
"%framework%\csc.exe" /nologo /target:winexe /optimize+ /codepage:65001 /out:"%~dp0DigitalOR.exe" /resource:"%~dp0MainWindow.xaml",MainWindow.xaml /reference:"%framework%\WPF\PresentationFramework.dll" /reference:"%framework%\WPF\PresentationCore.dll" /reference:"%framework%\WPF\WindowsBase.dll" /reference:System.Xaml.dll /reference:System.Net.Http.dll /reference:System.Web.Extensions.dll "%~dp0DigitalOR.cs"
