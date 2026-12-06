Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
ok = sh.AppActivate("PiGTui")
Set f = fso.CreateTextFile("C:\Users\Public\pigtest\tui-sendkeys-result.txt", True)
f.WriteLine "activated=" & ok
f.Close
If ok Then
  Set kf = fso.OpenTextFile("C:\Users\Public\pigtest\tui-keys.txt", 1)
  keys = kf.ReadAll
  kf.Close
  sh.SendKeys keys
End If
