enum NodeType{
    RegularFile,
    RegularEmptyFile,
    Directory,
    SymbolicLink,
    CharacterSpecialFile,
    BlockSpecialFile,
    Pipe,
    Socket
}

pub struct Node {
    node_type: NodeType,
    file_name: String,
    parent: Arc<Mutex<Node>>,
    children: Vec<Arc<Mutex<Node>>>

}