using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Shapes;
using Microsoft.Win32;

public sealed class DigitalOR
{
    readonly Window window;
    readonly JavaScriptSerializer json = new JavaScriptSerializer();
    readonly HttpClient http = new HttpClient { Timeout = TimeSpan.FromSeconds(55) };
    readonly string[] ids = { "robot", "operating_table", "cart" };
    readonly string[] checks = { "Robot", "Table", "Cart" };
    readonly Rect[] bounds = { new Rect(75, 96, 95, 55), new Rect(270, 75, 155, 70), new Rect(440, 205, 86, 45) };
    string file, previous, focus, destination;
    int session;
    Point camera;
    bool busy;

    [STAThread]
    public static void Main() { var app = new Application(); app.Run(new DigitalOR().window); }

    T UI<T>(string name) where T : FrameworkElement { return (T)window.FindName(name); }
    MediaElement Video { get { return UI<MediaElement>("Video"); } }
    Canvas Plan { get { return UI<Canvas>("Plan"); } }
    string Feedback { set { UI<TextBlock>("Feedback").Text = value; } }

    DigitalOR()
    {
        using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("MainWindow.xaml"))
            window = (Window)XamlReader.Load(stream);
        UI<TextBlock>("Stage").Text = "Capture";
        UI<Button>("Browse").Click += delegate {
            var dialog = new OpenFileDialog { Filter = "Video files|*.mp4;*.mov;*.avi;*.wmv;*.m4v|All files|*.*" };
            if (dialog.ShowDialog(window) != true) return;
            file = dialog.FileName;
            UI<TextBlock>("FileLabel").Text = file;
            ValidateCapture();
        };
        foreach (var name in checks) UI<CheckBox>(name).Click += delegate { ValidateCapture(); };
        UI<Button>("Explore").Click += delegate { OpenCapture(); };
        UI<Button>("Back").Click += delegate {
            session++;
            Video.Close();
            UI<DockPanel>("Workspace").Visibility = Visibility.Collapsed;
            UI<StackPanel>("Setup").Visibility = Visibility.Visible;
            UI<TextBlock>("Stage").Text = "Capture";
        };
        UI<Button>("Play").Click += delegate { Video.Play(); };
        UI<Button>("Pause").Click += delegate { Video.Pause(); };
        UI<Button>("Restart").Click += delegate { Video.Position = TimeSpan.Zero; Video.Play(); };
        Video.MediaFailed += delegate { UI<TextBlock>("VideoStatus").Text = "Playback failed. Try an H.264 MP4 or use the Unity stub."; };
        UI<TabControl>("Views").SelectionChanged += delegate {
            if (UI<TabControl>("Views").SelectedIndex == 1) Video.Pause();
        };
        Plan.MouseLeftButtonDown += delegate { Plan.Focus(); };
        Plan.KeyDown += delegate(object sender, KeyEventArgs e) {
            switch (e.Key) {
                case Key.W: camera.Y -= 8; break;
                case Key.S: camera.Y += 8; break;
                case Key.A: camera.X -= 8; break;
                case Key.D: camera.X += 8; break;
                default: return;
            }
            camera.X = Math.Max(7, Math.Min(613, camera.X));
            camera.Y = Math.Max(7, Math.Min(293, camera.Y));
            Draw(); e.Handled = true;
        };
        UI<Button>("Send").Click += delegate { Submit(); };
        UI<TextBox>("Prompt").KeyDown += delegate(object sender, KeyEventArgs e) {
            if (e.Key == Key.Enter) { e.Handled = true; Submit(); }
        };
        UI<ComboBox>("Mode").SelectionChanged += delegate { previous = null; };
        window.Closed += delegate { Video.Close(); http.Dispose(); };
    }

    bool Selected(int index) { return UI<CheckBox>(checks[index]).IsChecked == true; }
    void ValidateCapture() { UI<Button>("Explore").IsEnabled = File.Exists(file) && Enumerable.Range(0, ids.Length).Any(Selected); }
    void OpenCapture()
    {
        if (!File.Exists(file)) { ValidateCapture(); UI<TextBlock>("FileLabel").Text = "File unavailable. Choose a video again."; return; }
        session++; busy = false; previous = focus = destination = null;
        UI<Button>("Send").IsEnabled = UI<ComboBox>("Mode").IsEnabled = true;
        camera = new Point(35, 245);
        UI<StackPanel>("Setup").Visibility = Visibility.Collapsed;
        UI<DockPanel>("Workspace").Visibility = Visibility.Visible;
        UI<TextBlock>("CaptureTitle").Text = System.IO.Path.GetFileName(file);
        UI<TextBlock>("Stage").Text = "Explore";
        UI<TextBox>("Prompt").Clear();
        UI<TextBlock>("VideoStatus").Text = "";
        UI<TabControl>("Views").SelectedIndex = 0;
        Video.Source = new Uri(file); Video.Play();
        Feedback = "Try: Show me the " + Label(ids[Enumerable.Range(0, ids.Length).First(Selected)]) + ".";
        Draw();
    }
    static string Label(string id) { return id.Replace('_', ' '); }
    void Place(UIElement item, double x, double y) { Canvas.SetLeft(item,x); Canvas.SetTop(item,y); Plan.Children.Add(item); }
    void Draw()
    {
        Plan.Children.Clear();
        for (int i=0; i<ids.Length; i++) {
            if (!Selected(i)) continue;
            Rect r = bounds[i];
            bool active = ids[i] == focus || ids[i] == destination;
            Place(new Rectangle { Width=r.Width, Height=r.Height, RadiusX=5, RadiusY=5,
                Fill=active ? Brushes.Teal : Brushes.DarkSlateGray }, r.Left,r.Top);
            Place(new TextBlock { Text=Label(ids[i]), Foreground=Brushes.White }, r.Left+8,r.Top+10);
        }
        if (destination != null) {
            Rect a = bounds[Array.IndexOf(ids,focus)], b = bounds[Array.IndexOf(ids,destination)];
            Point p = Nearest(a,new Point(b.X+b.Width/2,b.Y+b.Height/2));
            Point q = Nearest(b,p); p = Nearest(a,q);
            Plan.Children.Add(new Line { X1=p.X,Y1=p.Y,X2=q.X,Y2=q.Y,Stroke=Brushes.DarkOrange,StrokeThickness=3 });
        }
        Place(new Ellipse { Width=14,Height=14,Fill=Brushes.OrangeRed,Stroke=Brushes.White },camera.X-7,camera.Y-7);
        Place(new TextBlock {Text="You",Foreground=Brushes.DarkSlateGray},camera.X+9,camera.Y-8);
    }
    static Point Nearest(Rect r, Point p) {
        return new Point(Math.Max(r.Left,Math.Min(r.Right,p.X)), Math.Max(r.Top,Math.Min(r.Bottom,p.Y)));
    }
    Dictionary<string,string> Offline(string text)
    {
        string words = text.ToLowerInvariant();
        bool measure = Regex.IsMatch(words, @"\b(distance|distant|far|gap|clearance|measure|between|close)\b");
        bool frame = Regex.IsMatch(words, @"\b(show|frame|focus|find|where|center|locate)\b");
        if (!frame && !measure && previous != null) { words = previous.ToLowerInvariant()+" "+words; measure=true; }
        string[] patterns = { @"\brobot\b", @"\btable\b", @"\b(cart|trolley)\b" };
        var matches = Enumerable.Range(0,3).Where(i=>Regex.IsMatch(words,patterns[i])).Select(i=>ids[i]).ToArray();
        if (measure && matches.Length == 2) return new Dictionary<string,string>{{"action","show_distance"},{"from",matches[0]},{"to",matches[1]}};
        if (frame && !measure && matches.Length == 1) return new Dictionary<string,string>{{"action","focus_object"},{"target",matches[0]}};
        return new Dictionary<string,string>{{"action","clarify"},{"message",measure ? "Which two selected objects should I measure between?" : "Try 'Show me the robot' or 'How far is the robot from the cart?'."}};
    }
    async void Submit()
    {
        string text = UI<TextBox>("Prompt").Text.Trim();
        if (busy || text.Length==0) return;
        int current = session;
        busy=true; UI<Button>("Send").IsEnabled=UI<ComboBox>("Mode").IsEnabled=false;
        try {
            Dictionary<string,string> action;
            if (UI<ComboBox>("Mode").SelectedIndex==0) action=Offline(text);
            else {
                Feedback="Waiting for the local bridge…";
                var payload = new Dictionary<string,string>{{"text",text}};
                if (previous!=null) payload["previous_text"]=previous;
                using (var body=new StringContent(json.Serialize(payload),Encoding.UTF8,"application/json"))
                using (var reply=await http.PostAsync("http://127.0.0.1:8000/command",body)) {
                    reply.EnsureSuccessStatusCode();
                    action=json.Deserialize<Dictionary<string,string>>(await reply.Content.ReadAsStringAsync());
                }
            }
            if (session!=current) return;
            if (action["action"]=="clarify") { previous=text; Feedback=action["message"]; }
            else {
                previous=null;
                bool distance=action["action"]=="show_distance";
                if (!distance && action["action"]!="focus_object") throw new FormatException("Unknown action.");
                string a=action[distance?"from":"target"], b=distance?action["to"]:null;
                var selected=Enumerable.Range(0,ids.Length).Where(Selected).Select(i=>ids[i]).ToArray();
                if (!selected.Contains(a) || (distance && (!selected.Contains(b) || a==b))) {
                    Feedback="Choose objects from this capture: "+String.Join(", ",selected.Select(Label))+"."; return;
                }
                focus=a; destination=b;
                Rect r=bounds[Array.IndexOf(ids,a)];
                if (distance) {
                    Rect s=bounds[Array.IndexOf(ids,b)];
                    double dx=Math.Max(0,Math.Max(r.Left-s.Right,s.Left-r.Right));
                    double dy=Math.Max(0,Math.Max(r.Top-s.Bottom,s.Top-r.Bottom));
                    Feedback=String.Format("Demo distance · {0} to {1}: {2:F2} m (simulated geometry).",Label(a),Label(b),Math.Sqrt(dx*dx+dy*dy)/100);
                } else { camera=new Point(r.Left-20,r.Bottom+15); Feedback="Stub camera focused on "+Label(a)+"."; }
                UI<TabControl>("Views").SelectedIndex=1; Draw(); Plan.Focus();
            }
            UI<TextBox>("Prompt").Clear();
        } catch (Exception ex) {
            if (session==current) Feedback="Command failed. Check the bridge on port 8000 or choose Offline examples. "+ex.Message;
        } finally {
            if (session==current) { busy=false; UI<Button>("Send").IsEnabled=UI<ComboBox>("Mode").IsEnabled=true; }
        }
    }
}
